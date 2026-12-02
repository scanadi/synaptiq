"""String-keyed dispatch shapes in TS/JS files.

A separate pass over the tree, so ``TypeScriptParser._walk`` stays untouched
apart from one call. It records three things:

* **Member roles** for the bare-identifier members of two object shapes. These
  become the ``role`` of the pair-callback CALLS edge the parser already emits
  for each member:
  - the ``handler`` of a *registry record* (a string ``name`` plus an identifier
    ``handler``: ``{ name: EVENT_NAME, cronPattern: "...", handler: fn }``) gets
    ``registry[name]:<key>``, plus ``cron[cronPattern]:<pattern>``;
  - a *handler map* (``const M = { "k": fn, other }``, every member an
    identifier) gets ``entry[M]:<k>`` and records ``M`` in ``map_defs``.
* **Message literals**: ``{ type: "companyTenantRecovery" }`` pairs whose key
  is one of :data:`PRODUCER_PROPS`, matched later against switch-case consumers.
* **Map reads**: ``M[expr]`` subscripts, matched later against handler maps.

Name keys and producer values may be same-file ``const`` aliases
(``const EVENT_NAME = OTHER_NAME = "billing-reconciliation"``); those chains are
resolved here.
"""

from __future__ import annotations

from tree_sitter import Node

from synaptiq.core.graph.edge_roles import keyed_role, merge_roles
from synaptiq.core.parsers.base import ParseResult

#: Object properties whose string value names a message kind.
PRODUCER_PROPS: frozenset[str] = frozenset({"type", "kind", "event", "eventType", "action"})
#: Property naming a registry record's key.
REGISTRY_KEY_PROP = "name"
#: Property naming a registry record's handler; a record needs one.
REGISTRY_HANDLER_PROP = "handler"
#: Sibling properties carrying a registry record's schedule.
CRON_PROPS: tuple[str, ...] = ("cronPattern", "cron", "schedule")

_WRAPPERS = frozenset({"as_expression", "satisfies_expression", "parenthesized_expression"})


def extract_ts_dispatch(root: Node, result: ParseResult) -> None:
    """Fill the dispatch fields of *result* from the tree rooted at *root*."""
    consts = _const_strings(root)
    stack = [root]
    while stack:
        node = stack.pop()
        ntype = node.type
        if ntype == "object":
            _object_roles(node, consts, result)
        elif ntype == "pair":
            _message_literal(node, consts, result)
        elif ntype == "subscript_expression":
            _map_read(node, result)
        stack.extend(reversed(node.children))


def _literal(node: Node | None) -> str | None:
    """Text of a plain string literal (no escapes or substitutions), else ``None``."""
    if node is None or node.type not in ("string", "template_string"):
        return None
    parts = list(node.named_children)
    if any(c.type != "string_fragment" for c in parts):
        return None
    return "".join(c.text.decode() for c in parts)


def _const_strings(root: Node) -> dict[str, str]:
    """``{name: value}`` for module-level ``const`` string aliases, chains resolved."""
    raw: dict[str, Node] = {}
    for child in root.named_children:
        decl = child
        if child.type == "export_statement":
            decl = child.child_by_field_name("declaration")
        if decl is None or decl.type != "lexical_declaration" or not decl.text.startswith(b"const"):
            continue
        for declarator in decl.named_children:
            if declarator.type != "variable_declarator":
                continue
            name = declarator.child_by_field_name("name")
            value = declarator.child_by_field_name("value")
            if name is not None and name.type == "identifier" and value is not None:
                raw[name.text.decode()] = value

    resolved: dict[str, str] = {}
    for name in raw:
        seen: set[str] = set()
        current = name
        while current in raw and current not in seen:
            seen.add(current)
            value = raw[current]
            literal = _literal(value)
            if literal is not None:
                resolved[name] = literal
                break
            if value.type != "identifier":
                break
            current = value.text.decode()
    return resolved


def _string_value(node: Node | None, consts: dict[str, str]) -> str | None:
    literal = _literal(node)
    if literal is not None:
        return literal
    if node is not None and node.type == "identifier":
        return consts.get(node.text.decode())
    return None


def _key_text(key: Node | None) -> str | None:
    if key is None:
        return None
    if key.type == "property_identifier":
        return key.text.decode()
    if key.type in ("string", "number"):
        return _literal(key) if key.type == "string" else key.text.decode()
    return None


def _bound_const_name(obj: Node) -> str | None:
    """``M`` when *obj* is the value of ``const M = {...}`` (through ``as``/``satisfies``)."""
    node = obj
    while node.parent is not None and node.parent.type in _WRAPPERS:
        node = node.parent
    declarator = node.parent
    if declarator is None or declarator.type != "variable_declarator":
        return None
    if declarator.child_by_field_name("value") != node:
        return None
    decl = declarator.parent
    if decl is None or decl.type != "lexical_declaration" or not decl.text.startswith(b"const"):
        return None
    name = declarator.child_by_field_name("name")
    return name.text.decode() if name is not None and name.type == "identifier" else None


def _object_roles(obj: Node, consts: dict[str, str], result: ParseResult) -> None:
    pairs: dict[str, Node] = {}
    for member in obj.named_children:
        if member.type == "pair":
            key = _key_text(member.child_by_field_name("key"))
            if key is not None:
                pairs.setdefault(key, member.child_by_field_name("value"))

    registry_key = _string_value(pairs.get(REGISTRY_KEY_PROP), consts)
    handler = pairs.get(REGISTRY_HANDLER_PROP)
    if registry_key is not None and handler is not None and handler.type == "identifier":
        role = keyed_role("registry", REGISTRY_KEY_PROP, [registry_key])
        for prop in CRON_PROPS:
            pattern = _string_value(pairs.get(prop), consts)
            if pattern is not None and role:
                role = merge_roles(role, keyed_role("cron", prop, [pattern]))
                break
        if role:
            for member in obj.named_children:
                if member.type != "pair":
                    continue
                if _key_text(member.child_by_field_name("key")) == REGISTRY_HANDLER_PROP:
                    line = member.start_point[0] + 1
                    result.member_roles.append((line, handler.text.decode(), role))
                    break
        return

    map_name = _bound_const_name(obj)
    if map_name is None:
        return
    entries: list[tuple[int, str, str]] = []
    for member in obj.named_children:
        if member.type == "shorthand_property_identifier":
            name = member.text.decode()
            entries.append((member.start_point[0] + 1, name, name))
        elif member.type == "pair":
            key = _key_text(member.child_by_field_name("key"))
            value = member.child_by_field_name("value")
            if key is None or value is None or value.type != "identifier":
                return
            entries.append((member.start_point[0] + 1, value.text.decode(), key))
        elif member.type != "comment":
            return
    if not entries:
        return
    result.map_defs.append(map_name)
    for line, target, key in entries:
        role = keyed_role("entry", map_name, [key])
        if role:
            result.member_roles.append((line, target, role))


def _message_literal(pair: Node, consts: dict[str, str], result: ParseResult) -> None:
    key = pair.child_by_field_name("key")
    if key is None or key.type != "property_identifier":
        return
    prop = key.text.decode()
    if prop not in PRODUCER_PROPS:
        return
    value = _string_value(pair.child_by_field_name("value"), consts)
    if value:
        result.message_literals.append((prop, value, pair.start_point[0] + 1, pair.start_point[1]))


def _map_read(node: Node, result: ParseResult) -> None:
    obj = node.child_by_field_name("object")
    index = node.child_by_field_name("index")
    if obj is None or obj.type != "identifier" or index is None:
        return
    if index.type == "number":
        return
    key = _literal(index) or ""
    result.map_reads.append((obj.text.decode(), key, node.start_point[0] + 1, node.start_point[1]))
