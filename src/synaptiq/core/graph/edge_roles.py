"""Provenance roles carried by CALLS edges in the ``role`` column.

A CALLS edge's ``role`` names *how* the call was found. ``""`` (or ``NULL``)
means a plain static call site, which keeps every pre-existing CALLS row valid.
Any other value is a ``;``-joined, sorted set of role tokens, e.g. ``"rest"`` or
``"direct;rest"`` when one caller/callee pair has more than one provenance.
``|`` and ``:`` are reserved for use *inside* one token (``case[e.type]:k1|k2``).

A **case token** ``case[<discriminant>]:<k1>|<k2>...`` marks a call made inside
string ``switch`` cases on ``<discriminant>``. Merging folds every case token of
one discriminant into a single token whose keys are the sorted union, so the
stored value stays a deterministic sorted set however the cases were visited.

Later edge producers add a token and, if it should read differently, a label in
:data:`_ROLE_LABELS`; nothing else here needs to change.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from synaptiq.core.graph.model import GraphRelationship, RelType

#: Token for a static call site inside a merged role set (stored alone as ``""``).
ROLE_DIRECT = "direct"
#: Token for an HTTP client call linked to a REST endpoint handler.
ROLE_REST = "rest"
#: Token for code handing a function-valued object property to whatever calls
#: it (``lib({ onEvent: () => {} })``, a returned or exported object).
ROLE_REGISTER = "register"
#: Prefix of a tRPC client/helper call linked to a router procedure; the full
#: token is ``trpc:<router path>`` (``trpc:billing.getStripeBillingStatus``).
ROLE_TRPC = "trpc"
#: Separator between tokens in a merged role set.
ROLE_SEPARATOR = ";"

#: Key separator inside a keyed token.
CASE_KEY_SEPARATOR = "|"
#: Keys stored per keyed token; past this the sorted keys are cut and
#: :data:`TRUNCATED_KEY` is appended. Cutting the sorted union is order-
#: independent, so merges stay deterministic.
MAX_STORED_KEYS = 64
#: Marker key closing a truncated key list (never a real key in practice).
TRUNCATED_KEY = "\u2026"
#: Keys shown by :func:`role_label` before the rest are summarised as ``(and N more)``.
CASE_LABEL_MAX_KEYS = 5

#: Keyed token kinds ``kind[qualifier]:k1|k2``. Static kinds come from one file's
#: parse (switch cases, registry records, handler-map entries); link kinds come
#: from cross-file joins (message producer -> case handler, map read -> entry).
KEYED_STATIC_KINDS: frozenset[str] = frozenset({"case", "registry", "cron", "entry"})
KEYED_LINK_KINDS: frozenset[str] = frozenset({"msg", "lookup"})
_KEYED_KINDS = KEYED_STATIC_KINDS | KEYED_LINK_KINDS
_QUOTE = '"'

_CASE_DISCRIMINANT = re.compile(r"[A-Za-z_$][\w$]*(?:\??\.[A-Za-z_$][\w$]*)*")
_CASE_KEY_RESERVED = frozenset(";|\r\n")

#: Edges below this confidence (fuzzy name matches, weak refs) are heuristic.
HEURISTIC_CONFIDENCE_BELOW = 0.8

_ROLE_LABELS: dict[str, str] = {
    ROLE_DIRECT: "call",
    ROLE_REST: "REST",
    ROLE_REGISTER: "registered",
    ROLE_TRPC: "tRPC",
}


def keyed_role(kind: str, qualifier: str, keys: Iterable[str]) -> str:
    """Build the ``kind[qualifier]:k1|k2`` token (sorted, de-duplicated keys).

    Returns ``""`` (no label) when the qualifier is not an identifier or member
    chain, or no key survives: keys that are empty or contain a reserved
    separator (``;``, ``|``, a newline) are dropped.
    """
    if kind not in _KEYED_KINDS or not _CASE_DISCRIMINANT.fullmatch(qualifier):
        return ""
    kept = {k for k in keys if k and not (_CASE_KEY_RESERVED & set(k))}
    if not kept:
        return ""
    return f"{kind}[{qualifier}]:{_join_keys(kept)}"


def _join_keys(keys: set[str]) -> str:
    """Sorted keys, cut to :data:`MAX_STORED_KEYS` with a trailing marker."""
    truncated = TRUNCATED_KEY in keys
    real = sorted(keys - {TRUNCATED_KEY})
    if truncated or len(real) > MAX_STORED_KEYS:
        return CASE_KEY_SEPARATOR.join([*real[:MAX_STORED_KEYS], TRUNCATED_KEY])
    return CASE_KEY_SEPARATOR.join(real)


def case_role(discriminant: str, keys: Iterable[str]) -> str:
    """The case token for *keys* of a switch on *discriminant* (see :func:`keyed_role`)."""
    return keyed_role("case", discriminant, keys)


def split_keyed(token: str) -> tuple[str, str, list[str]] | None:
    """``kind[q]:k1|k2`` -> ``(kind, q, [k1, k2])``; ``None`` for other tokens."""
    kind, sep, rest = token.partition("[")
    if not sep or kind not in _KEYED_KINDS or "]:" not in rest:
        return None
    qualifier, keys = rest.split("]:", 1)
    return kind, qualifier, keys.split(CASE_KEY_SEPARATOR)


def parse_roles(role: str | None) -> tuple[str, ...]:
    """Split a stored role value into its sorted token tuple (``""`` -> direct).

    Keyed tokens of one kind and qualifier fold into one token (sorted key
    union), e.g. two case tokens on the same discriminant.
    """
    tokens: set[str] = set()
    keyed: dict[tuple[str, str], set[str]] = {}
    for token in (role or "").split(ROLE_SEPARATOR):
        if not token:
            continue
        parts = split_keyed(token)
        if parts is None:
            tokens.add(token)
        else:
            keyed.setdefault((parts[0], parts[1]), set()).update(parts[2])
    for (kind, qualifier), keys in keyed.items():
        tokens.add(f"{kind}[{qualifier}]:{_join_keys(keys)}")
    return tuple(sorted(tokens)) if tokens else (ROLE_DIRECT,)


def merge_roles(*roles: str | None) -> str:
    """Union stored role values into one; a pure direct set stays ``""``."""
    tokens = set(parse_roles(ROLE_SEPARATOR.join(t for r in roles for t in parse_roles(r))))
    if tokens == {ROLE_DIRECT}:
        return ""
    return ROLE_SEPARATOR.join(sorted(tokens))


def _shown(keys: list[str], quote: str = "") -> str:
    truncated = TRUNCATED_KEY in keys
    keys = [k for k in keys if k != TRUNCATED_KEY]
    shown = CASE_KEY_SEPARATOR.join(f"{quote}{k}{quote}" for k in keys[:CASE_LABEL_MAX_KEYS])
    hidden = len(keys) - CASE_LABEL_MAX_KEYS
    if truncated:
        return shown + " (and more)"
    return shown + (f" (and {hidden} more)" if hidden > 0 else "")


def _token_label(token: str) -> str:
    parts = split_keyed(token)
    if parts is None:
        if token in _ROLE_LABELS:
            return _ROLE_LABELS[token]
        kind, sep, detail = token.partition(":")  # ``trpc:billing.getX``
        if sep and kind in _ROLE_LABELS:
            return f"{_ROLE_LABELS[kind]} {detail}"
        return token
    kind, qualifier, keys = parts
    if kind == "case":
        return f"case {qualifier} = {_shown(keys)}"
    if kind == "msg":
        return f"message {qualifier}={_shown(keys)}"
    if kind == "lookup":
        return f"registry {qualifier}[{_shown(keys, _QUOTE)}]"
    if kind == "entry":
        return f"map {qualifier}[{_shown(keys, _QUOTE)}]"
    if kind == "registry":
        return f"registered {qualifier} = {_shown(keys)}"
    return f"cron {_shown(keys)}"


def role_label(role: str | None) -> str:
    """Human label for a stored role value, e.g. ``"call"``, ``"REST"``, ``"call+REST"``.

    Keyed tokens read ``case e.type = a|b``, ``message type=k`` or
    ``registry toolHandlers["k"]``; past :data:`CASE_LABEL_MAX_KEYS` keys they
    end ``(and N more)``.
    """
    return "+".join(_token_label(t) for t in parse_roles(role))


#: Tokens written by cross-file linking. The link refresh owns them: it strips
#: them from a stored row to recover the row's static (per-file) role.
_LINK_TOKENS: frozenset[str] = frozenset({ROLE_REST})


def is_link_token(token: str) -> bool:
    """Whether *token* comes from cross-file linking rather than one file's parse."""
    if token in _LINK_TOKENS or token.startswith(f"{ROLE_TRPC}:"):
        return True
    parts = split_keyed(token)
    return parts is not None and parts[0] in KEYED_LINK_KINDS


def split_link_roles(role: str | None) -> tuple[str, str]:
    """``(static_role, link_role)`` of a stored value; each canonical, ``""`` if none.

    ``static_role`` is ``""`` both for a direct call and for a row that is
    link-only; callers that care tell them apart from the manifest.
    """
    tokens = parse_roles(role)
    links = [t for t in tokens if is_link_token(t)]
    static = [t for t in tokens if not is_link_token(t)]
    link_role = ROLE_SEPARATOR.join(links)
    if not static or static == [ROLE_DIRECT]:
        return "", link_role
    return ROLE_SEPARATOR.join(static), link_role


def is_heuristic_edge(confidence: float) -> bool:
    """Whether a CALLS edge was inferred rather than resolved."""
    return confidence < HEURISTIC_CONFIDENCE_BELOW


def coalesce_call_edges(rels: Iterable[GraphRelationship]) -> list[GraphRelationship]:
    """Collapse CALLS edges sharing ``(source, target)`` into one edge.

    The storage layer keeps one CALLS row per pair, so every writer (bulk load,
    row-by-row insert, incremental delta) runs this first: the surviving edge
    keeps the first edge's id and position, the max confidence, and the union of
    roles. Non-CALLS edges pass through unchanged and in order.
    """
    out: list[GraphRelationship] = []
    by_pair: dict[tuple[str, str], int] = {}
    for rel in rels:
        if rel.type is not RelType.CALLS:
            out.append(rel)
            continue
        key = (rel.source, rel.target)
        idx = by_pair.get(key)
        if idx is None:
            by_pair[key] = len(out)
            out.append(rel)
            continue
        kept = out[idx]
        kept_props = kept.properties or {}
        new_props = rel.properties or {}
        merged = {**new_props, **kept_props}
        merged["confidence"] = max(
            float(kept_props.get("confidence", 1.0)), float(new_props.get("confidence", 1.0))
        )
        merged["role"] = merge_roles(kept_props.get("role"), new_props.get("role"))
        out[idx] = GraphRelationship(
            id=kept.id, type=kept.type, source=kept.source, target=kept.target, properties=merged
        )
    return out
