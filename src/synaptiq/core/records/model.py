"""Config, discovery, and parsing for linked records.

A record is a Markdown file with YAML frontmatter::

    ---
    id: br:billing/free-plan-access
    status: accepted
    disputed: false
    governs:
      - symbol: src/billing/plans.ts#isFreePlan
      - path: migrations/0042_add_discounts.sql
      - column: account.plan
    links:
      depends_on:
        - id: br:billing/discount-until-expiry
          effect: Why a change there changes this record.
      independent_of: [br:billing/trial-length]
    ---

    **Rule:** One-line statement.

``symbol`` (``path#Name``) and ``path`` anchors bind to indexed code; every
other anchor kind is kept as an external anchor and never resolved.
"""

from __future__ import annotations

import hashlib
import json
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

CONFIG_FILENAME = "synaptiq.toml"

#: Anchor kinds bound to indexed code; any other kind is external.
CODE_ANCHOR_KINDS = ("symbol", "path")

#: Resolution outcomes stored per anchor target.
RESOLVED_SYMBOL = "symbol"
RESOLVED_DECLARED = "declared"
RESOLVED_PATH = "path"
RESOLVED_EXTERNAL = "external"
UNRESOLVED = "unresolved"

_FRONTMATTER = re.compile(r"^---\r?\n([\s\S]*?)\r?\n---(?:\r?\n|$)([\s\S]*)$")


class RecordsConfigError(ValueError):
    """``synaptiq.toml`` exists but its ``[records]`` table is invalid."""


@dataclass(frozen=True)
class ComputedLinkConfig:
    """Thresholds for computed (suggested) links between records."""

    max_anchor_callers: int = 10
    max_caller_lines: int = 800


@dataclass(frozen=True)
class RecordsConfig:
    paths: tuple[str, ...]
    label: str = "Record"
    id_prefix: str = ""
    link_types: tuple[str, ...] = ()
    independent_link_types: tuple[str, ...] = ()
    computed: ComputedLinkConfig = field(default_factory=ComputedLinkConfig)

    def to_dict(self) -> dict[str, Any]:
        return {
            "paths": list(self.paths),
            "label": self.label,
            "id_prefix": self.id_prefix,
            "link_types": list(self.link_types),
            "independent_link_types": list(self.independent_link_types),
            "computed": {
                "max_anchor_callers": self.computed.max_anchor_callers,
                "max_caller_lines": self.computed.max_caller_lines,
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RecordsConfig:
        computed = data.get("computed") or {}
        return cls(
            paths=tuple(data.get("paths") or ()),
            label=str(data.get("label") or "Record"),
            id_prefix=str(data.get("id_prefix") or ""),
            link_types=tuple(data.get("link_types") or ()),
            independent_link_types=tuple(data.get("independent_link_types") or ()),
            computed=ComputedLinkConfig(
                max_anchor_callers=int(computed.get("max_anchor_callers", 10)),
                max_caller_lines=int(computed.get("max_caller_lines", 800)),
            ),
        )


@dataclass
class AnchorTarget:
    resolution: str
    node_id: str = ""


@dataclass
class Anchor:
    kind: str
    value: str
    expects: str = ""
    targets: list[AnchorTarget] = field(default_factory=list)

    @property
    def text(self) -> str:
        return f"{self.kind}: {self.value}"

    @property
    def is_code(self) -> bool:
        return self.kind in CODE_ANCHOR_KINDS

    def symbol_parts(self) -> tuple[str, str]:
        path, _, name = self.value.partition("#")
        return path, name


@dataclass
class RecordLink:
    link_type: str
    target: str
    effect: str = ""


@dataclass
class LinkedRecord:
    record_id: str
    source_path: str
    status: str = ""
    disputed: bool = False
    summary: str = ""
    anchors: list[Anchor] = field(default_factory=list)
    links: list[RecordLink] = field(default_factory=list)


@dataclass
class RecordIndex:
    """Every parsed record of one repo plus how its anchors resolved."""

    config: RecordsConfig
    records: list[LinkedRecord] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    fingerprint: dict[str, str] = field(default_factory=dict)
    changed_files: int = 0

    @property
    def unresolved_count(self) -> int:
        return sum(
            1
            for record in self.records
            for anchor in record.anchors
            if any(t.resolution == UNRESOLVED for t in anchor.targets)
        )


def load_config(repo_path: Path) -> RecordsConfig | None:
    """Read ``synaptiq.toml``'s ``[records]`` table, or ``None`` when absent."""
    config_path = repo_path / CONFIG_FILENAME
    if not config_path.is_file():
        return None
    try:
        data = tomllib.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise RecordsConfigError(f"{CONFIG_FILENAME} is not valid TOML: {exc}") from exc
    table = data.get("records")
    if table is None:
        return None
    if not isinstance(table, dict):
        raise RecordsConfigError(f"{CONFIG_FILENAME} [records] must be a table")
    paths = table.get("paths")
    if not isinstance(paths, list) or not paths or not all(isinstance(p, str) for p in paths):
        raise RecordsConfigError(f"{CONFIG_FILENAME} [records] paths must list one or more folders")
    for key in ("link_types", "independent_link_types"):
        value = table.get(key, [])
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise RecordsConfigError(f"{CONFIG_FILENAME} [records] {key} must be a list of names")
    computed = table.get("computed", {})
    if not isinstance(computed, dict):
        raise RecordsConfigError(f"{CONFIG_FILENAME} [records.computed] must be a table")
    folders = [p.strip("/") for p in paths]
    if any(not f or ".." in Path(f).parts for f in folders):
        raise RecordsConfigError(
            f"{CONFIG_FILENAME} [records] paths must be folders inside the repository"
        )
    return RecordsConfig.from_dict({**table, "paths": folders})


def discover_record_files(repo_path: Path, config: RecordsConfig) -> list[str]:
    """Repo-relative paths of every ``*.md`` record under the configured folders."""
    found: set[str] = set()
    root = repo_path.resolve()
    for folder in config.paths:
        base = repo_path / folder
        if not base.is_dir():
            continue
        for path in base.rglob("*.md"):
            if path.is_file() and path.resolve().is_relative_to(root):
                found.add(path.relative_to(repo_path).as_posix())
    return sorted(found)


def fingerprint_files(repo_path: Path, files: list[str]) -> dict[str, str]:
    return {rel: hashlib.sha256((repo_path / rel).read_bytes()).hexdigest() for rel in files}


def _summary(body: str, label: str) -> str:
    marker = f"**{label}:**"
    lines = [line.strip() for line in body.splitlines() if line.strip()]
    for line in lines:
        if line.startswith(marker):
            return line[len(marker) :].strip()
    return lines[0] if lines else ""


MAX_FRONTMATTER_BYTES = 64 * 1024


class _NoAliasLoader(yaml.SafeLoader):
    def compose_node(self, parent: Any, index: Any) -> Any:
        if self.check_event(yaml.AliasEvent):
            event = self.peek_event()
            raise yaml.composer.ComposerError(
                None, None, "YAML aliases are not allowed in record frontmatter", event.start_mark
            )
        return super().compose_node(parent, index)


def _scalar(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return ""
    return str(value)


def _parse_anchor(item: Any) -> Anchor | None:
    if not isinstance(item, dict):
        return None
    kinds = [key for key in item if key != "expects"]
    if len(kinds) != 1:
        return None
    kind = str(kinds[0])
    value = item[kinds[0]]
    if not isinstance(value, str) or not value.strip():
        return None
    expects = item.get("expects")
    return Anchor(kind=kind, value=value.strip(), expects=_scalar(expects))


def _parse_links(
    raw: Any, config: RecordsConfig, where: str, warnings: list[str]
) -> list[RecordLink]:
    if raw is None:
        return []
    if not isinstance(raw, dict):
        warnings.append(f"{where}: links must be a mapping")
        return []
    links: list[RecordLink] = []
    for link_type, items in raw.items():
        if link_type not in config.link_types:
            warnings.append(f"{where}: unknown link type '{link_type}' (not in {CONFIG_FILENAME})")
            continue
        if not isinstance(items, list):
            warnings.append(f"{where}: links.{link_type} must be a list")
            continue
        for item in items:
            if isinstance(item, dict):
                target, effect = item.get("id"), item.get("effect")
            else:
                target, effect = item, ""
            if not isinstance(target, str) or not target:
                warnings.append(f"{where}: links.{link_type} entry has no id")
                continue
            links.append(
                RecordLink(link_type=str(link_type), target=target, effect=_scalar(effect))
            )
    return links


def parse_record(
    rel_path: str, text: str, config: RecordsConfig, warnings: list[str]
) -> LinkedRecord | None:
    """Parse one record file; problems are appended to *warnings* and skip it."""
    match = _FRONTMATTER.match(text)
    if not match:
        warnings.append(f"{rel_path}: missing YAML frontmatter between --- lines")
        return None
    if len(match.group(1).encode()) > MAX_FRONTMATTER_BYTES:
        warnings.append(f"{rel_path}: frontmatter exceeds {MAX_FRONTMATTER_BYTES} bytes")
        return None
    try:
        data = yaml.load(match.group(1), Loader=_NoAliasLoader)  # noqa: S506
    except yaml.YAMLError as exc:
        warnings.append(f"{rel_path}: invalid YAML frontmatter ({exc.__class__.__name__})")
        return None
    if not isinstance(data, dict):
        warnings.append(f"{rel_path}: frontmatter must be a mapping")
        return None
    record_id = data.get("id")
    if not isinstance(record_id, str) or not record_id.startswith(config.id_prefix):
        warnings.append(f"{rel_path}: id must be a string starting with '{config.id_prefix}'")
        return None
    anchors: list[Anchor] = []
    governs = data.get("governs") or []
    if not isinstance(governs, list):
        warnings.append(f"{record_id}: governs must be a list of anchors")
        governs = []
    for index, item in enumerate(governs):
        anchor = _parse_anchor(item)
        if anchor is None:
            warnings.append(f"{record_id}: governs[{index}] is not a single-kind anchor")
            continue
        anchors.append(anchor)
    return LinkedRecord(
        record_id=record_id,
        source_path=rel_path,
        status=_scalar(data.get("status")),
        disputed=data.get("disputed") is True,
        summary=_summary(match.group(2), config.label),
        anchors=anchors,
        links=_parse_links(data.get("links"), config, record_id, warnings),
    )


def parse_records(
    repo_path: Path, config: RecordsConfig
) -> tuple[list[LinkedRecord], list[str], dict[str, str]]:
    """Discover and parse every record; returns ``(records, warnings, fingerprint)``."""
    warnings: list[str] = []
    files = discover_record_files(repo_path, config)
    records: list[LinkedRecord] = []
    seen: dict[str, str] = {}
    for rel in files:
        try:
            text = (repo_path / rel).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            warnings.append(f"{rel}: unreadable ({exc.__class__.__name__})")
            continue
        record = parse_record(rel, text, config, warnings)
        if record is None:
            continue
        if record.record_id in seen:
            warnings.append(
                f"{rel}: duplicate id {record.record_id} (also in {seen[record.record_id]})"
            )
            continue
        seen[record.record_id] = rel
        records.append(record)
    return records, warnings, fingerprint_files(repo_path, files)


# ---------------------------------------------------------------------------
# Storage rows (column order is contractual with LadybugBackend's record DDL)
# ---------------------------------------------------------------------------


def index_to_rows(index: RecordIndex) -> dict[str, list[list[Any]]]:
    records: list[list[Any]] = []
    anchors: list[list[Any]] = []
    links: list[list[Any]] = []
    for record in index.records:
        data = {"status": record.status, "disputed": record.disputed, "summary": record.summary}
        records.append([record.record_id, index.config.label, record.source_path, json.dumps(data)])
        for a_index, anchor in enumerate(record.anchors):
            for t_index, target in enumerate(anchor.targets or [AnchorTarget(UNRESOLVED)]):
                anchors.append(
                    [
                        f"{record.record_id}|{a_index}|{t_index}",
                        record.record_id,
                        a_index,
                        anchor.kind,
                        anchor.value,
                        anchor.expects,
                        target.resolution,
                        target.node_id,
                    ]
                )
        for l_index, link in enumerate(record.links):
            links.append(
                [
                    f"{record.record_id}|{l_index}",
                    record.record_id,
                    link.target,
                    link.link_type,
                    link.effect,
                ]
            )
    state = {
        "config": index.config.to_dict(),
        "warnings": index.warnings,
        "fingerprint": index.fingerprint,
    }
    return {"records": records, "anchors": anchors, "links": links, "state": state}


def rows_to_index(raw: dict[str, Any]) -> RecordIndex | None:
    """Rebuild a :class:`RecordIndex` from :meth:`LadybugBackend.read_linked_records`."""
    state = raw.get("state")
    if not isinstance(state, dict):
        return None
    index = RecordIndex(
        config=RecordsConfig.from_dict(state.get("config") or {}),
        warnings=list(state.get("warnings") or []),
        fingerprint=dict(state.get("fingerprint") or {}),
    )
    by_id: dict[str, LinkedRecord] = {}
    for record_id, _label, source_path, data_json in raw.get("records") or []:
        data = json.loads(data_json or "{}")
        record = LinkedRecord(
            record_id=record_id,
            source_path=source_path,
            status=data.get("status", ""),
            disputed=bool(data.get("disputed")),
            summary=data.get("summary", ""),
        )
        by_id[record_id] = record
        index.records.append(record)
    grouped: dict[tuple[str, int], Anchor] = {}
    for row in sorted(raw.get("anchors") or [], key=lambda r: (r[1], r[2], r[0])):
        _key, record_id, a_index, kind, value, expects, resolution, node_id = row
        record = by_id.get(record_id)
        if record is None:
            continue
        anchor = grouped.get((record_id, a_index))
        if anchor is None:
            anchor = Anchor(kind=kind, value=value, expects=expects or "")
            grouped[(record_id, a_index)] = anchor
            record.anchors.append(anchor)
        anchor.targets.append(AnchorTarget(resolution=resolution, node_id=node_id or ""))
    for row in sorted(raw.get("links") or [], key=lambda r: (r[1], int(r[0].rsplit("|", 1)[-1]))):
        _key, from_record, to_record, link_type, effect = row
        record = by_id.get(from_record)
        if record is not None:
            record.links.append(RecordLink(link_type=link_type, target=to_record, effect=effect))
    index.records.sort(key=lambda r: r.record_id)
    return index
