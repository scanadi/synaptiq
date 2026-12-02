"""TypeScript / TSX / JavaScript parser using tree-sitter.

Extracts symbols (functions, classes, methods, interfaces, type aliases),
imports, call expressions, type annotation references, and heritage
(extends / implements) relationships from TypeScript, TSX, and JavaScript
source files.
"""

from __future__ import annotations

import re

import tree_sitter_javascript as tsjavascript
import tree_sitter_typescript as tstypescript
from tree_sitter import Language, Node, Parser

from synaptiq.core.parsers.base import (
    CallInfo,
    DispatchCase,
    ImportInfo,
    LanguageParser,
    ParseResult,
    SymbolInfo,
    TypeRef,
    VarTypeInfo,
)
from synaptiq.core.parsers.ts_dispatch import extract_ts_dispatch

TS_LANGUAGE = Language(tstypescript.language_typescript())
TSX_LANGUAGE = Language(tstypescript.language_tsx())
JS_LANGUAGE = Language(tsjavascript.language())

_DIALECT_MAP: dict[str, Language] = {
    "typescript": TS_LANGUAGE,
    "tsx": TSX_LANGUAGE,
    "javascript": JS_LANGUAGE,
}

_BUILTIN_TYPES: frozenset[str] = frozenset(
    {
        "string",
        "number",
        "boolean",
        "void",
        "any",
        "unknown",
        "never",
        "null",
        "undefined",
        "object",
    }
)

# Wrapper nodes that can occupy the `function` field of a call_expression.
# When explicit type arguments are present, the grammar resolves the
# `await fn<T>(x)` vs `await fn < T > (x)` ambiguity by binding the unary
# operator to the callee: call_expression(function: await_expression(fn),
# type_arguments, arguments).  Unwrap these to reach the real callee —
# otherwise generic awaited calls produce no CALLS edge and their targets
# get false-flagged as dead code.
_CALLEE_WRAPPERS: frozenset[str] = frozenset(
    {
        "await_expression",
        "parenthesized_expression",
        "non_null_expression",
        "as_expression",
        "satisfies_expression",
    }
)

# Function-valued object properties.
_FUNCTION_VALUE_TYPES: frozenset[str] = frozenset({"arrow_function", "function_expression"})

# Nodes an object literal passes through unchanged on its way to its owner.
_EXPRESSION_WRAPPERS: frozenset[str] = frozenset(
    {
        "parenthesized_expression",
        "as_expression",
        "satisfies_expression",
        "non_null_expression",
        "type_assertion",
        "ternary_expression",
    }
)

_IDENTIFIER_RE = re.compile(r"[A-Za-z_$][\w$]*")

# Callees that take a callback but return data, so ``{ ids: rows.map(fn) }``
# is a data property, not a function-valued one.
_DATA_CALLEES: frozenset[str] = frozenset(
    {
        "map", "filter", "reduce", "reduceRight", "find", "findIndex", "findLast",
        "findLastIndex", "some", "every", "flatMap", "forEach", "sort", "toSorted",
        "from", "then", "catch", "finally", "useMemo", "computed",
    }
)

# Wrappers peeled off a switch discriminant: `switch ((e as Event).type!)`.
_DISPATCH_WRAPPERS: frozenset[str] = frozenset(
    {
        "parenthesized_expression",
        "non_null_expression",
        "as_expression",
        "satisfies_expression",
    }
)


def _unwrap_expression(node: Node) -> Node:
    while node.type in _EXPRESSION_WRAPPERS and node.type != "ternary_expression":
        inner = node.named_child(0)
        if inner is None:
            break
        node = inner
    return node


def _callee_name(call: Node) -> str:
    func = call.child_by_field_name("function")
    while func is not None and func.type in _CALLEE_WRAPPERS:
        func = func.named_child(0)
    if func is None:
        return ""
    if func.type == "member_expression":
        prop = func.child_by_field_name("property")
        return prop.text.decode() if prop is not None else ""
    return func.text.decode() if func.type == "identifier" else ""


def _assignment_target_name(assignment: Node) -> str:
    left = assignment.child_by_field_name("left")
    if left is None:
        return ""
    if left.type == "member_expression":
        prop = left.child_by_field_name("property")
        return prop.text.decode() if prop is not None else ""
    return left.text.decode() if left.type == "identifier" else ""


def _call_result_owner(call: Node | None) -> str:
    """Name the result of *call* is stored under, else the callee name.

    Climbs the call chain (``router({...}).meta(x)``, ``await f({...})``) to
    the expression that holds the result.
    """
    if call is None or call.type != "call_expression":
        return ""
    top = call
    while top.parent is not None and (
        top.parent.type in ("member_expression", "await_expression")
        or top.parent.type in _EXPRESSION_WRAPPERS
        or (
            top.parent.type == "call_expression"
            and top.parent.child_by_field_name("function") == top
        )
    ):
        top = top.parent
    holder = top.parent
    if holder is not None:
        if holder.type == "variable_declarator":
            name_node = holder.child_by_field_name("name")
            if name_node is not None and name_node.type == "identifier":
                return name_node.text.decode()
        elif holder.type == "pair":
            key = holder.child_by_field_name("key")
            if key is not None:
                return key.text.decode()
        elif holder.type == "assignment_expression":
            name = _assignment_target_name(holder)
            if name:
                return name
    return _callee_name(call)


#: Transient SymbolInfo property: ``[name, scope_start, scope_end]`` of the
#: variable holding the member's object, which escapes if that name is
#: exported, passed, returned or assigned. Removed by
#: :func:`_resolve_named_object_escapes`.
_ESCAPES_BY_NAME = "_escapes_by_name"


def _cols(node: Node) -> list[int]:
    """``[start_col, end_col]``: lets line containment skip same-line calls outside *node*."""
    return [node.start_point[1], node.end_point[1]]


def _escape_properties(
    owner: tuple[str, bool, tuple[str, int, int] | None] | None,
) -> dict[str, object]:
    if owner is None:
        return {}
    if owner[1]:
        return {"escapes": True}
    return {_ESCAPES_BY_NAME: list(owner[2])} if owner[2] else {}


def _escaping_identifier(node: Node) -> bool:
    """Whether identifier *node* hands its value out: a call argument, a
    returned value, an assignment's right side, or an arrow's body."""
    child, parent = node, node.parent
    while parent is not None and parent.type in _EXPRESSION_WRAPPERS:
        child, parent = parent, parent.parent
    if parent is None:
        return False
    if parent.type in ("arguments", "return_statement"):
        return True
    if parent.type == "assignment_expression":
        return parent.child_by_field_name("right") == child
    if parent.type == "arrow_function":
        return parent.child_by_field_name("body") == child
    return False


def _resolve_named_object_escapes(result: ParseResult, root: Node) -> None:
    """``const api = {...}`` escapes by name too: ``export { api }`` /
    ``export default api`` / ``module.exports = api`` anywhere, or
    ``lib(api)`` / ``return api`` / ``x.y = api`` inside its declaring scope."""
    pending = [s for s in result.symbols if _ESCAPES_BY_NAME in s.properties]
    if not pending:
        return
    exported = set(result.exports)
    names = {s.properties[_ESCAPES_BY_NAME][0] for s in pending}
    uses: dict[str, list[int]] = {}
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == "identifier":
            name = node.text.decode()
            if name in names and _escaping_identifier(node):
                uses.setdefault(name, []).append(node.start_byte)
        stack.extend(node.children)
    for symbol in pending:
        name, scope_start, scope_end = symbol.properties.pop(_ESCAPES_BY_NAME)
        if name in exported or any(scope_start <= b < scope_end for b in uses.get(name, ())):
            symbol.properties["escapes"] = True


def _enclosing_function_name(node: Node) -> str:
    """Name of the function *node* sits in (``function f``, ``const f = () =>``, method)."""
    current: Node | None = node
    while current is not None:
        if current.type in ("function_declaration", "method_definition"):
            name_node = current.child_by_field_name("name")
            return name_node.text.decode() if name_node is not None else ""
        if current.type in _FUNCTION_VALUE_TYPES:
            parent = current.parent
            if parent is not None and parent.type == "variable_declarator":
                name_node = parent.child_by_field_name("name")
                return name_node.text.decode() if name_node is not None else ""
            if parent is not None and parent.type == "pair":
                key = parent.child_by_field_name("key")
                return key.text.decode() if key is not None else ""
            return ""
        current = current.parent
    return ""


_IDENTIFIER_KEY_RE = re.compile(r"[A-Za-z_$][\w$]*")


def _subscript_key(index: Node | None) -> str:
    """The key of ``obj["key"]`` when it is a plain identifier-shaped string, else ``""``."""
    if index is None or index.type != "string":
        return ""
    parts = index.named_children
    if len(parts) != 1 or parts[0].type != "string_fragment":
        return ""
    key = parts[0].text.decode()
    return key if _IDENTIFIER_KEY_RE.fullmatch(key) else ""


def _dispatch_path(node: Node) -> str:
    """Normalized identifier/member-chain text of a switch value (``e.type``).

    A string-literal subscript with an identifier-shaped key (``e["type"]``)
    normalizes like the member access (``e.type``). Returns ``""`` for anything
    else (calls, computed subscripts, literals): those switches get no labels.
    """
    while node.type in _DISPATCH_WRAPPERS and node.named_children:
        node = node.named_children[0]
    if node.type in ("identifier", "this"):
        return node.text.decode()
    if node.type == "subscript_expression":
        obj = node.child_by_field_name("object")
        index = node.child_by_field_name("index")
        key = _subscript_key(index)
        base = _dispatch_path(obj) if obj is not None and key else ""
        if not base:
            return ""
        sep = "?." if node.child_by_field_name("optional_chain") is not None else "."
        return f"{base}{sep}{key}"
    if node.type != "member_expression":
        return ""
    obj = node.child_by_field_name("object")
    prop = node.child_by_field_name("property")
    if obj is None or prop is None or prop.type != "property_identifier":
        return ""
    base = _dispatch_path(obj)
    if not base:
        return ""
    sep = "?." if node.child_by_field_name("optional_chain") is not None else "."
    return f"{base}{sep}{prop.text.decode()}"


def _case_body_terminates(statements: list[Node]) -> bool:
    """True when a case body never falls through to the next case.

    Syntactic only (see :func:`_statements_terminate`); anything not proven to
    terminate counts as falling through, which can only add keys.
    """
    return _statements_terminate(statements, break_exits=True)


def _statements_terminate(statements: list[Node], *, break_exits: bool) -> bool:
    """Whether a statement list always leaves via its last statement."""
    last = next((s for s in reversed(statements) if s.type != "comment"), None)
    return last is not None and _statement_terminates(last, break_exits=break_exits)


def _statement_terminates(node: Node, *, break_exits: bool) -> bool:
    """Whether *node* never completes normally.

    ``return``/``throw``/``continue`` always leave; ``break`` leaves the case
    only when *break_exits* (inside a nested ``switch`` it just ends that
    switch). A block terminates by its last statement; ``if`` when both
    branches do; ``try`` when its ``finally`` does, or its body and ``catch``
    both do; a nested ``switch`` when it has a ``default`` and every case
    body terminates without ``break``. Anything else falls through.
    """
    ntype = node.type
    if ntype in ("return_statement", "throw_statement", "continue_statement"):
        return True
    if ntype == "break_statement":
        return break_exits
    if ntype == "statement_block":
        return _statements_terminate(node.named_children, break_exits=break_exits)
    if ntype == "if_statement":
        then = node.child_by_field_name("consequence")
        alternative = node.child_by_field_name("alternative")
        if then is None or alternative is None:
            return False
        branch = next((c for c in alternative.named_children if c.type != "comment"), None)
        return (
            _statement_terminates(then, break_exits=break_exits)
            and branch is not None
            and _statement_terminates(branch, break_exits=break_exits)
        )
    if ntype == "try_statement":
        finalizer = node.child_by_field_name("finalizer")
        final_body = finalizer.child_by_field_name("body") if finalizer is not None else None
        if final_body is not None and _statement_terminates(final_body, break_exits=break_exits):
            return True
        body = node.child_by_field_name("body")
        if body is None or not _statement_terminates(body, break_exits=break_exits):
            return False
        handler = node.child_by_field_name("handler")
        if handler is None:
            return True
        handler_body = handler.child_by_field_name("body")
        return handler_body is not None and _statement_terminates(
            handler_body, break_exits=break_exits
        )
    if ntype == "switch_statement":
        body = node.child_by_field_name("body")
        if body is None:
            return False
        cases = [c for c in body.named_children if c.type in ("switch_case", "switch_default")]
        if not cases or not any(c.type == "switch_default" for c in cases):
            return False
        for case in cases:
            statements = case.children_by_field_name("body")
            if not statements:
                if case is cases[-1]:
                    return False
                continue  # stacked label: falls into the next body
            if not _statements_terminate(statements, break_exits=False):
                return False
        return True
    return False


def _case_key(value: Node | None) -> str | None:
    """The key of a plain string-literal case test, else ``None``.

    Accepts ``"k"``, ``'k'`` and substitution-free template literals; escapes
    and substitutions make the test non-literal.
    """
    if value is None or value.type not in ("string", "template_string"):
        return None
    parts = list(value.named_children)
    if any(c.type != "string_fragment" for c in parts):
        return None
    return "".join(c.text.decode() for c in parts)


class TypeScriptParser(LanguageParser):
    """Parse TypeScript, TSX, or JavaScript files via tree-sitter.

    Args:
        dialect: One of ``"typescript"``, ``"tsx"``, or ``"javascript"``.
    """

    def __init__(self, dialect: str = "typescript") -> None:
        if dialect not in _DIALECT_MAP:
            raise ValueError(
                f"Unknown dialect {dialect!r}. "
                f"Expected one of: {', '.join(sorted(_DIALECT_MAP))}"
            )
        self.dialect = dialect
        self._language = _DIALECT_MAP[dialect]
        self._parser = Parser(self._language)

    def parse(self, content: str, file_path: str) -> ParseResult:
        """Parse *content* and return an intermediate :class:`ParseResult`."""
        tree = self._parser.parse(content.encode("utf-8"))

        result = ParseResult()
        self._walk(tree.root_node, content, result)
        self._add_import_then_export_reexports(tree.root_node, result)
        _resolve_named_object_escapes(result, tree.root_node)
        extract_ts_dispatch(tree.root_node, result)
        return result

    def _add_import_then_export_reexports(self, root: Node, result: ParseResult) -> None:
        """Treat ``import { x } from "./a"; export { x }`` as ``export { x } from "./a"``.

        A source-less ``export { ... }`` naming an imported binding re-exports
        it, so emit an ``is_reexport`` import for barrel following. Bindings
        come from the top-level import statements (local name -> module and
        imported name); namespace imports are skipped (not a symbol).
        """
        bindings: dict[str, tuple[str, str]] = {}
        exported: list[tuple[str, str]] = []
        for stmt in root.children:
            if stmt.type == "import_statement":
                source_node = stmt.child_by_field_name("source")
                module = self._string_value(source_node) if source_node is not None else ""
                if not module:
                    continue
                for clause in stmt.children:
                    if clause.type != "import_clause":
                        continue
                    for part in clause.children:
                        if part.type == "identifier":
                            # Default import: matched by local name, as calls do.
                            bindings[part.text.decode()] = (module, part.text.decode())
                        elif part.type == "named_imports":
                            for spec in part.children:
                                if spec.type != "import_specifier":
                                    continue
                                name_node = spec.child_by_field_name("name")
                                if name_node is None:
                                    continue
                                alias_node = spec.child_by_field_name("alias")
                                local = (alias_node or name_node).text.decode()
                                bindings[local] = (module, name_node.text.decode())
            elif stmt.type == "export_statement" and stmt.child_by_field_name("source") is None:
                for clause in stmt.children:
                    if clause.type != "export_clause":
                        continue
                    for spec in clause.children:
                        if spec.type != "export_specifier":
                            continue
                        name_node = spec.child_by_field_name("name")
                        if name_node is None:
                            continue
                        alias_node = spec.child_by_field_name("alias")
                        local = name_node.text.decode()
                        exported.append((local, (alias_node or name_node).text.decode()))

        by_module: dict[str, list[str]] = {}
        for local, as_name in exported:
            binding = bindings.get(local)
            if binding is None:
                continue
            module, imported = binding
            entry = as_name if as_name == imported else f"{as_name}={imported}"
            by_module.setdefault(module, []).append(entry)
        for module, names in by_module.items():
            result.imports.append(
                ImportInfo(
                    module=module,
                    names=names,
                    is_relative=module.startswith("."),
                    is_reexport=True,
                )
            )

    def _walk(self, node: Node, source: str, result: ParseResult) -> None:
        """Walk the tree recursively, dispatching on node type.

        Each node is visited exactly once: the extractors never recurse
        back into ``_walk``, only the single child loop below does.
        """
        ntype = node.type

        if ntype == "export_statement":
            self._extract_export(node, source, result)
        elif ntype == "function_declaration":
            self._extract_function_declaration(node, source, result)
        elif ntype in ("lexical_declaration", "variable_declaration"):
            self._extract_variable_declaration(node, source, result)
        elif ntype == "class_declaration":
            self._extract_class(node, source, result)
        elif ntype == "interface_declaration":
            self._extract_interface(node, source, result)
        elif ntype == "type_alias_declaration":
            self._extract_type_alias(node, source, result)
        elif ntype == "import_statement":
            self._extract_import(node, source, result)
        elif ntype == "call_expression":
            self._extract_call(node, source, result)
        elif ntype == "new_expression":
            self._extract_new_expression(node, source, result)
        elif ntype == "switch_statement":
            self._extract_dispatch_cases(node, result)
        elif ntype == "expression_statement":
            self._maybe_extract_module_exports(node, source, result)
        elif ntype == "method_definition":
            self._extract_method(node, source, result)
        elif ntype == "jsx_self_closing_element":
            self._extract_jsx_reference(node, source, result)
        elif ntype == "jsx_opening_element":
            self._extract_jsx_reference(node, source, result)
        elif ntype == "jsx_expression":
            self._extract_jsx_expression_references(node, source, result)
        elif ntype == "pair":
            self._extract_object_property_callback(node, source, result)
            self._extract_object_property_function(node, result)
        elif ntype == "shorthand_property_identifier":
            # { handleClick } is shorthand for { handleClick: handleClick }.
            # Plain data objects ({ id, name }) produce the same node type,
            # so mark as weak — only high-confidence resolution links it.
            name = node.text.decode()
            line = node.start_point[0] + 1
            result.calls.append(
                CallInfo(name=name, line=line, column=node.start_point[1], is_weak_ref=True)
            )

        for child in node.children:
            self._walk(child, source, result)

    def _extract_export(
        self, node: Node, source: str, result: ParseResult
    ) -> None:
        """Handle ``export`` statements — mark exported symbol names.

        Handles ``export function foo()``, ``export class Bar``,
        ``export const baz = ...``, and ``export { name1, name2 }``.
        """
        for child in node.children:
            if child.type in (
                "function_declaration",
                "class_declaration",
                "interface_declaration",
                "type_alias_declaration",
            ):
                name_node = child.child_by_field_name("name")
                if name_node is not None:
                    result.exports.append(name_node.text.decode())
            elif child.type in ("lexical_declaration", "variable_declaration"):
                for sub in child.children:
                    if sub.type == "variable_declarator":
                        name_node = sub.child_by_field_name("name")
                        if name_node is not None:
                            result.exports.append(name_node.text.decode())
            elif child.type == "export_clause":
                # export { name1, name2 }
                for spec in child.children:
                    if spec.type == "export_specifier":
                        name_node = spec.child_by_field_name("name")
                        if name_node is not None:
                            result.exports.append(name_node.text.decode())
            elif child.type == "identifier":
                # export default SomeIdentifier
                result.exports.append(child.text.decode())

        # Check for re-export source: export { ... } from './module' or export * from './module'
        source_node = node.child_by_field_name("source")
        if source_node is not None:
            module_str = self._string_value(source_node)
            if module_str:
                # This is a re-export — also emit an import so IMPORTS edges are created
                names: list[str] = []
                for child in node.children:
                    if child.type == "export_clause":
                        for spec in child.children:
                            if spec.type == "export_specifier":
                                name = self._reexport_name(spec)
                                if name:
                                    names.append(name)
                # export * from '...' has no export_clause — wildcard re-export
                result.imports.append(
                    ImportInfo(
                        module=module_str,
                        names=names,
                        is_relative=module_str.startswith("."),
                        is_reexport=True,
                    )
                )

    @staticmethod
    def _reexport_name(spec: Node) -> str:
        """Re-export entry for one ``export_specifier``: ``b=a`` for ``a as b``.

        The exported name comes first because that is what an importer asks
        the barrel for; ``a`` is the name to look up in the re-exported module.
        """
        name_node = spec.child_by_field_name("name")
        if name_node is None:
            return ""
        local = name_node.text.decode()
        alias_node = spec.child_by_field_name("alias")
        if alias_node is None or alias_node.text.decode() == local:
            return local
        return f"{alias_node.text.decode()}={local}"

    def _maybe_extract_module_exports(
        self, node: Node, source: str, result: ParseResult
    ) -> None:
        """Handle ``module.exports = X`` and ``module.exports = { A, B }``."""
        for child in node.children:
            if child.type != "assignment_expression":
                continue
            left = child.child_by_field_name("left")
            right = child.child_by_field_name("right")
            if left is None or right is None:
                continue

            left_text = left.text.decode()
            if left_text not in ("module.exports", "exports"):
                continue

            if right.type == "identifier":
                result.exports.append(right.text.decode())
            elif right.type == "object":
                # module.exports = { Foo, Bar, baz: something }
                for prop in right.children:
                    if prop.type == "shorthand_property_identifier":
                        result.exports.append(prop.text.decode())
                    elif prop.type == "pair":
                        key_node = prop.child_by_field_name("key")
                        if key_node is not None:
                            result.exports.append(key_node.text.decode())

    def _extract_function_declaration(
        self, node: Node, source: str, result: ParseResult
    ) -> None:
        name_node = node.child_by_field_name("name")
        if name_node is None:
            return

        name = name_node.text.decode()
        start_line = node.start_point[0] + 1
        end_line = node.end_point[0] + 1
        content = node.text.decode()
        signature = self._build_function_signature(node, name)

        result.symbols.append(
            SymbolInfo(
                name=name,
                kind="function",
                start_line=start_line,
                end_line=end_line,
                content=content,
                signature=signature,
            )
        )

        self._extract_function_types(node, name, result)

    def _extract_method(self, node: Node, source: str, result: ParseResult) -> None:
        """Extract a method_definition inside a class body."""
        name_node = node.child_by_field_name("name")
        if name_node is None:
            return

        name = name_node.text.decode()
        start_line = node.start_point[0] + 1
        end_line = node.end_point[0] + 1
        content = node.text.decode()

        class_name = self._find_parent_class_name(node)

        signature = self._build_function_signature(node, name)

        owner = self._object_owner(node.parent) if node.parent.type == "object" else None
        result.symbols.append(
            SymbolInfo(
                name=name,
                kind="method",
                start_line=start_line,
                end_line=end_line,
                content=content,
                signature=signature,
                class_name=class_name,
                properties={
                    **_escape_properties(owner),
                    **({"cols": _cols(node)} if node.parent.type == "object" else {}),
                },
            )
        )

        self._extract_function_types(node, name, result)

    def _extract_variable_declaration(
        self, node: Node, source: str, result: ParseResult
    ) -> None:
        """Handle arrow functions, function expressions, require() calls, and type inference."""
        for child in node.children:
            if child.type != "variable_declarator":
                continue

            name_node = child.child_by_field_name("name")
            value_node = child.child_by_field_name("value")
            if name_node is None or value_node is None:
                continue

            var_name = name_node.text.decode()

            if value_node.type in ("arrow_function", "function_expression"):
                self._extract_assigned_function(child, var_name, value_node, result)
            elif value_node.type == "call_expression":
                self._maybe_extract_require(child, var_name, value_node, result)
            elif value_node.type == "new_expression":
                # const pool = new Pool() → infer pool: Pool
                constructor_node = value_node.child_by_field_name("constructor")
                if constructor_node is not None and constructor_node.type == "identifier":
                    result.variable_types.append(
                        VarTypeInfo(
                            var_name=var_name,
                            type_name=constructor_node.text.decode(),
                            line=node.start_point[0] + 1,
                        )
                    )

            self._extract_variable_type_annotation(child, result)

    def _extract_assigned_function(
        self,
        declarator_node: Node,
        name: str,
        func_node: Node,
        result: ParseResult,
    ) -> None:
        """Extract an arrow function or function expression assigned to a variable."""
        outer = declarator_node.parent
        if outer is None:
            outer = declarator_node

        start_line = outer.start_point[0] + 1
        end_line = outer.end_point[0] + 1
        content = outer.text.decode()
        signature = self._build_function_signature(func_node, name)

        result.symbols.append(
            SymbolInfo(
                name=name,
                kind="function",
                start_line=start_line,
                end_line=end_line,
                content=content,
                signature=signature,
            )
        )

        self._extract_function_types(func_node, name, result)

    def _maybe_extract_require(
        self,
        declarator_node: Node,
        var_name: str,
        call_node: Node,
        result: ParseResult,
    ) -> None:
        """If the call is ``require('./foo')``, emit an ImportInfo."""
        func_node = call_node.child_by_field_name("function")
        if func_node is None or func_node.text.decode() != "require":
            return

        args = call_node.child_by_field_name("arguments")
        if args is None:
            return

        module_str = ""
        for arg_child in args.children:
            if arg_child.type == "string":
                module_str = self._string_value(arg_child)
                break

        if not module_str:
            return

        result.imports.append(
            ImportInfo(
                module=module_str,
                names=[var_name],
                is_relative=module_str.startswith("."),
            )
        )

    def _extract_class(self, node: Node, source: str, result: ParseResult) -> None:
        name_node = node.child_by_field_name("name")
        if name_node is None:
            return

        name = name_node.text.decode()
        start_line = node.start_point[0] + 1
        end_line = node.end_point[0] + 1
        content = node.text.decode()

        result.symbols.append(
            SymbolInfo(
                name=name,
                kind="class",
                start_line=start_line,
                end_line=end_line,
                content=content,
            )
        )

        for child in node.children:
            if child.type == "class_heritage":
                self._extract_class_heritage(name, child, result)

    def _extract_class_heritage(
        self, class_name: str, heritage_node: Node, result: ParseResult
    ) -> None:
        for child in heritage_node.children:
            if child.type == "extends_clause":
                for sub in child.children:
                    if sub.type in ("identifier", "type_identifier"):
                        result.heritage.append((class_name, "extends", sub.text.decode()))
                    elif sub.type == "generic_type":
                        name_node = sub.child_by_field_name("name")
                        if name_node is not None:
                            result.heritage.append(
                                (class_name, "extends", name_node.text.decode())
                            )
            elif child.type == "implements_clause":
                for sub in child.children:
                    if sub.type in ("identifier", "type_identifier"):
                        result.heritage.append((class_name, "implements", sub.text.decode()))
                    elif sub.type == "generic_type":
                        name_node = sub.child_by_field_name("name")
                        if name_node is not None:
                            result.heritage.append(
                                (class_name, "implements", name_node.text.decode())
                            )

    def _extract_interface(self, node: Node, source: str, result: ParseResult) -> None:
        name_node = node.child_by_field_name("name")
        if name_node is None:
            return

        name = name_node.text.decode()
        start_line = node.start_point[0] + 1
        end_line = node.end_point[0] + 1
        content = node.text.decode()

        result.symbols.append(
            SymbolInfo(
                name=name,
                kind="interface",
                start_line=start_line,
                end_line=end_line,
                content=content,
            )
        )

        for child in node.children:
            if child.type == "extends_type_clause":
                for sub in child.children:
                    if sub.type in ("identifier", "type_identifier"):
                        result.heritage.append((name, "extends", sub.text.decode()))

    def _extract_type_alias(self, node: Node, source: str, result: ParseResult) -> None:
        name_node = node.child_by_field_name("name")
        if name_node is None:
            return

        name = name_node.text.decode()
        start_line = node.start_point[0] + 1
        end_line = node.end_point[0] + 1
        content = node.text.decode()

        result.symbols.append(
            SymbolInfo(
                name=name,
                kind="type_alias",
                start_line=start_line,
                end_line=end_line,
                content=content,
            )
        )

    def _extract_import(self, node: Node, source: str, result: ParseResult) -> None:
        """Handle ES module import statements."""
        module_str = ""
        names: list[str] = []
        alias = ""

        source_node = node.child_by_field_name("source")
        if source_node is not None:
            module_str = self._string_value(source_node)
        else:
            # Fallback: look for a string child after 'from'.
            for child in node.children:
                if child.type == "string":
                    module_str = self._string_value(child)
                    break

        if not module_str:
            return

        import_clause = None
        for child in node.children:
            if child.type == "import_clause":
                import_clause = child
                break

        if import_clause is not None:
            for clause_child in import_clause.children:
                if clause_child.type == "named_imports":
                    # import { A, B } from '...'
                    for spec in clause_child.children:
                        if spec.type == "import_specifier":
                            name_node = spec.child_by_field_name("name")
                            if name_node is not None:
                                # ``a as b`` -> ``b=a`` (local name first, as
                                # calls use it), like aliased re-exports.
                                names.append(self._reexport_name(spec))
                elif clause_child.type == "namespace_import":
                    # import * as utils from '...'
                    for ns_child in clause_child.children:
                        if ns_child.type == "identifier":
                            alias = ns_child.text.decode()
                            names.append(alias)
                            break
                elif clause_child.type == "identifier":
                    # import Foo from '...'  (default import)
                    names.append(clause_child.text.decode())

        result.imports.append(
            ImportInfo(
                module=module_str,
                names=names,
                is_relative=module_str.startswith("."),
                alias=alias,
            )
        )

    def _extract_call(self, node: Node, source: str, result: ParseResult) -> None:
        func_node = node.child_by_field_name("function")
        if func_node is None:
            return

        while func_node is not None and func_node.type in _CALLEE_WRAPPERS:
            func_node = func_node.named_child(0)
        if func_node is None:
            return

        line = node.start_point[0] + 1
        column = node.start_point[1]
        arguments = self._extract_identifier_arguments(node)

        if func_node.type == "member_expression":
            obj_node = func_node.child_by_field_name("object")
            prop_node = func_node.child_by_field_name("property")
            if prop_node is not None:
                receiver = obj_node.text.decode() if obj_node else ""
                result.calls.append(
                    CallInfo(
                        name=prop_node.text.decode(),
                        line=line,
                        column=column,
                        receiver=receiver,
                        arguments=arguments,
                    )
                )
        elif func_node.type == "import":
            # Dynamic import: import('./Foo') — emit an import so IMPORTS edges are created
            args = node.child_by_field_name("arguments")
            if args:
                for arg_child in args.children:
                    if arg_child.type == "string":
                        module_str = self._string_value(arg_child)
                        if module_str:
                            result.imports.append(
                                ImportInfo(
                                    module=module_str,
                                    names=[],
                                    is_relative=module_str.startswith("."),
                                )
                            )
        elif func_node.type == "identifier":
            name = func_node.text.decode()
            # Skip require() since it's handled as an import.
            if name != "require":
                result.calls.append(
                    CallInfo(name=name, line=line, arguments=arguments, column=column)
                )

    def _extract_new_expression(
        self, node: Node, source: str, result: ParseResult
    ) -> None:
        """Handle ``new ClassName(args)`` — emit a CallInfo targeting the class."""
        constructor_node = node.child_by_field_name("constructor")
        if constructor_node is None:
            return

        line = node.start_point[0] + 1
        column = node.start_point[1]
        arguments = self._extract_identifier_arguments(node)

        if constructor_node.type == "identifier":
            result.calls.append(
                CallInfo(
                    name=constructor_node.text.decode(),
                    line=line,
                    column=column,
                    arguments=arguments,
                )
            )
        elif constructor_node.type == "member_expression":
            obj_node = constructor_node.child_by_field_name("object")
            prop_node = constructor_node.child_by_field_name("property")
            if prop_node is not None:
                receiver = obj_node.text.decode() if obj_node else ""
                result.calls.append(
                    CallInfo(
                        name=prop_node.text.decode(),
                        line=line,
                        column=column,
                        receiver=receiver,
                        arguments=arguments,
                    )
                )

    def _extract_dispatch_cases(self, node: Node, result: ParseResult) -> None:
        """Record each string-keyed case body of a ``switch`` as a DispatchCase.

        Stacked empty cases pass their keys on to the next body, and so does a
        body that can fall through (it does not end in ``break``/``return``/
        ``throw``/``continue``), following JS semantics; ``default:`` and
        non-string cases add no key but mark the group ``also_unkeyed``.
        Nested switches are visited by ``_walk`` on their own.
        """
        value = node.child_by_field_name("value")
        body = node.child_by_field_name("body")
        discriminant = _dispatch_path(value) if value is not None else ""
        if not discriminant or body is None:
            return
        prop = discriminant.rsplit(".", 1)[1] if "." in discriminant else ""
        keys: list[str] = []
        unkeyed = False
        for case in body.named_children:
            if case.type == "switch_default":
                unkeyed = True
            elif case.type == "switch_case":
                key = _case_key(case.child_by_field_name("value"))
                if key is None:
                    unkeyed = True
                else:
                    keys.append(key)
            else:
                continue
            statements = case.children_by_field_name("body")
            if not statements:
                continue
            if keys:
                result.dispatch_cases.append(
                    DispatchCase(
                        discriminant=discriminant,
                        prop=prop,
                        keys=sorted(set(keys)),
                        start_line=case.start_point[0] + 1,
                        end_line=case.end_point[0] + 1,
                        also_unkeyed=unkeyed,
                        start_col=case.start_point[1],
                        end_col=case.end_point[1],
                    )
                )
            if _case_body_terminates(statements):
                keys = []
                unkeyed = False

    def _extract_jsx_reference(
        self, node: Node, source: str, result: ParseResult
    ) -> None:
        """Handle ``<Component />`` and ``<Component>`` — emit a CallInfo for the tag name.

        Skips lowercase tags (native HTML elements like ``<div>``, ``<span>``).
        """
        for child in node.children:
            if child.type == "identifier":
                name = child.text.decode()
                if name[0].isupper():  # React components are PascalCase
                    line = node.start_point[0] + 1
                    result.calls.append(CallInfo(name=name, line=line, column=node.start_point[1]))
                break
            elif child.type == "member_expression":
                # e.g., <motion.div> or <Foo.Bar>
                obj = child.child_by_field_name("object")
                prop = child.child_by_field_name("property")
                if obj and prop:
                    line = node.start_point[0] + 1
                    result.calls.append(CallInfo(
                        name=prop.text.decode(),
                        line=line, column=node.start_point[1],
                        receiver=obj.text.decode(),
                    ))
                break

    def _extract_jsx_expression_references(
        self, node: Node, source: str, result: ParseResult
    ) -> None:
        """Extract identifier references from JSX expressions like ``{handleClick}``.

        Also handles ternary expressions ``{cond ? handlerA : handlerB}``
        one level deep.
        """
        for child in node.children:
            if child.type == "identifier":
                name = child.text.decode()
                if not name[0].isupper() and not name.startswith("_"):
                    line = node.start_point[0] + 1
                    result.calls.append(CallInfo(name=name, line=line, column=node.start_point[1]))
            elif child.type == "member_expression":
                obj = child.child_by_field_name("object")
                prop = child.child_by_field_name("property")
                if obj and prop:
                    line = node.start_point[0] + 1
                    result.calls.append(CallInfo(
                        name=prop.text.decode(),
                        line=line, column=node.start_point[1],
                        receiver=obj.text.decode(),
                    ))
            elif child.type == "ternary_expression":
                # {condition ? handlerA : handlerB}
                consequence = child.child_by_field_name("consequence")
                alternative = child.child_by_field_name("alternative")
                for branch in (consequence, alternative):
                    if branch is not None and branch.type == "identifier":
                        name = branch.text.decode()
                        line = branch.start_point[0] + 1
                        result.calls.append(
                            CallInfo(name=name, line=line, column=branch.start_point[1])
                        )

    def _extract_object_property_callback(
        self, node: Node, source: str, result: ParseResult
    ) -> None:
        """Extract callback references from object properties like ``{ onSuccess: handleFn }``."""
        key_node = node.child_by_field_name("key")
        value_node = node.child_by_field_name("value")
        if key_node is None or value_node is None:
            return
        # Only extract if the value is a bare identifier (not a complex expression)
        if value_node.type == "identifier":
            name = value_node.text.decode()
            line = node.start_point[0] + 1
            result.calls.append(CallInfo(name=name, line=line, column=node.start_point[1]))

    def _extract_object_property_function(self, node: Node, result: ParseResult) -> None:
        """Make ``{ key: () => {} }`` / ``{ key: builder.query(fn) }`` a method symbol.

        The method is named by the key and owned by :meth:`_object_owner`.
        Properties of objects inside an array (scenario lists, middleware
        arrays) are skipped: they are reached by index or by a string id,
        never by name.
        """
        key_node = node.child_by_field_name("key")
        value_node = node.child_by_field_name("value")
        obj = node.parent
        if key_node is None or value_node is None or obj is None or obj.type != "object":
            return
        func_node = self._property_function_value(value_node)
        if func_node is None:
            return
        name = self._property_key_name(key_node)
        if not name:
            return
        owner = self._object_owner(obj)
        if owner is None:
            return
        properties: dict[str, object] = {
            "object_property": True,
            **_escape_properties(owner),
            "cols": _cols(node),
        }

        result.symbols.append(
            SymbolInfo(
                name=name,
                kind="method",
                start_line=node.start_point[0] + 1,
                end_line=node.end_point[0] + 1,
                content=node.text.decode(),
                signature=self._build_function_signature(func_node, name),
                class_name=self._find_parent_class_name(node),
                properties=properties,
            )
        )
        self._extract_function_types(func_node, name, result)

    @staticmethod
    def _property_function_value(value_node: Node) -> Node | None:
        """Return the function a property value defines, or ``None``.

        Accepts an arrow / function expression, or a call (chain) whose last
        argument is one, e.g. ``protectedProcedure.input(s).query(async () => {})``.
        """
        value_node = _unwrap_expression(value_node)
        if value_node.type in _FUNCTION_VALUE_TYPES:
            return value_node
        if value_node.type != "call_expression" or _callee_name(value_node) in _DATA_CALLEES:
            return None
        args = value_node.child_by_field_name("arguments")
        if args is None or args.named_child_count == 0:
            return None
        last = _unwrap_expression(args.named_children[-1])
        return last if last.type in _FUNCTION_VALUE_TYPES else None

    @staticmethod
    def _property_key_name(key_node: Node) -> str:
        """Return an identifier-like property key, or ``""`` (computed / odd keys)."""
        if key_node.type == "property_identifier":
            return key_node.text.decode()
        if key_node.type == "string":
            text = TypeScriptParser._string_value(key_node)
            if _IDENTIFIER_RE.fullmatch(text):
                return text
        return ""

    @staticmethod
    def _object_owner(obj: Node) -> tuple[str, bool, tuple[str, int, int] | None] | None:
        """Return ``(owner, escapes, variable)`` for an object literal, ``None`` inside an array.

        The owner is the nearest name the object is reachable by: the
        enclosing pair key, the declared variable (also when the object is an
        argument of a call whose result is assigned: ``const r = router({...})``
        is owned by ``r``), the assignment target, the enclosing function for a
        returned object, or else the callee. ``owner_name`` may be ``""``.

        The object *escapes* when it leaves its scope: passed as an argument,
        returned, exported, or assigned to something. Escaping objects' function
        properties are dispatched by whatever receives them. ``variable`` is
        ``(name, scope_start, scope_end)`` for the non-exported variable holding
        the outermost object (``None`` if none): it escapes too when exported by
        name, or passed, returned or assigned by name inside its scope.
        """
        owner: str | None = None
        current = obj
        while True:
            parent = current.parent
            while parent is not None and parent.type in _EXPRESSION_WRAPPERS:
                current, parent = parent, parent.parent
            if parent is None:
                return owner or "", False, None
            ptype = parent.type
            if ptype == "array":
                return None
            if ptype == "pair":
                if owner is None:
                    key = parent.child_by_field_name("key")
                    owner = key.text.decode() if key is not None else ""
                outer = parent.parent
                if outer is None or outer.type != "object":
                    return owner, False, None
                # Keep walking: escape (and array membership) is decided by
                # the outermost object literal.
                current = outer
                continue
            if ptype == "variable_declarator":
                name_node = parent.child_by_field_name("name")
                if owner is None:
                    owner = name_node.text.decode() if name_node is not None else ""
                declaration = parent.parent
                exported = (
                    declaration is not None
                    and declaration.parent is not None
                    and declaration.parent.type == "export_statement"
                )
                variable = None
                if not exported and name_node is not None and declaration is not None:
                    scope = declaration.parent or declaration
                    variable = (name_node.text.decode(), scope.start_byte, scope.end_byte)
                return owner, exported, variable
            if ptype == "arguments":
                if owner is None:
                    owner = _call_result_owner(parent.parent)
                return owner, True, None
            if ptype in ("return_statement", "arrow_function"):
                if owner is None:
                    owner = _enclosing_function_name(parent)
                return owner, True, None
            if ptype == "assignment_expression":
                if owner is None:
                    owner = _assignment_target_name(parent)
                return owner, True, None
            if ptype == "export_statement":
                return owner or "default", True, None
            return owner or "", False, None

    @staticmethod
    def _extract_identifier_arguments(call_node: Node) -> list[str]:
        """Extract bare identifier arguments from a call_expression node."""
        args_node = call_node.child_by_field_name("arguments")
        if args_node is None:
            return []

        identifiers: list[str] = []
        for child in args_node.children:
            if child.type == "identifier":
                identifiers.append(child.text.decode())
        return identifiers

    def _extract_function_types(
        self, func_node: Node, func_name: str, result: ParseResult
    ) -> None:
        """Extract parameter types and return type from a function-like node."""
        params = func_node.child_by_field_name("parameters")
        if params is None:
            # Some nodes use "formal_parameters" via children iteration.
            for child in func_node.children:
                if child.type == "formal_parameters":
                    params = child
                    break

        if params is not None:
            for param in params.children:
                if param.type in ("required_parameter", "optional_parameter"):
                    param_name_node = param.child_by_field_name("name")
                    if param_name_node is None:
                        # Fallback: first identifier child.
                        for sub in param.children:
                            if sub.type == "identifier":
                                param_name_node = sub
                                break
                    if param_name_node is None:
                        continue

                    param_name = param_name_node.text.decode()

                    for sub in param.children:
                        if sub.type == "type_annotation":
                            type_name = self._type_annotation_name(sub)
                            if type_name and type_name.lower() not in _BUILTIN_TYPES:
                                result.type_refs.append(
                                    TypeRef(
                                        name=type_name,
                                        kind="param",
                                        line=sub.start_point[0] + 1,
                                        param_name=param_name,
                                    )
                                )

        # Return type: type_annotation directly on the function node (not inside params).
        for child in func_node.children:
            if child.type == "type_annotation":
                type_name = self._type_annotation_name(child)
                if type_name and type_name.lower() not in _BUILTIN_TYPES:
                    result.type_refs.append(
                        TypeRef(
                            name=type_name,
                            kind="return",
                            line=child.start_point[0] + 1,
                        )
                    )

    def _extract_variable_type_annotation(
        self, declarator_node: Node, result: ParseResult
    ) -> None:
        """Extract type from ``const x: Config = ...``."""
        name_node = declarator_node.child_by_field_name("name")
        for child in declarator_node.children:
            if child.type == "type_annotation":
                type_name = self._type_annotation_name(child)
                if type_name and type_name.lower() not in _BUILTIN_TYPES:
                    result.type_refs.append(
                        TypeRef(
                            name=type_name,
                            kind="variable",
                            line=child.start_point[0] + 1,
                        )
                    )
                    # Also record as variable-to-type mapping for receiver resolution
                    if name_node is not None:
                        result.variable_types.append(
                            VarTypeInfo(
                                var_name=name_node.text.decode(),
                                type_name=type_name,
                                line=child.start_point[0] + 1,
                            )
                        )

    @staticmethod
    def _type_annotation_name(annotation_node: Node) -> str:
        """Return the simple type name from a ``type_annotation`` node.

        Handles ``type_identifier``, ``predefined_type``, and ``identifier``
        children.  For compound types (unions, generics, etc.) returns the
        text of the first recognisable child.
        """
        for child in annotation_node.children:
            if child.type in ("type_identifier", "predefined_type", "identifier"):
                return child.text.decode()
        return ""

    @staticmethod
    def _string_value(string_node: Node) -> str:
        """Extract the raw string value from a tree-sitter ``string`` node.

        String nodes look like: string -> [quote, string_fragment, quote].
        """
        for child in string_node.children:
            if child.type == "string_fragment":
                return child.text.decode()
        # Fallback: strip outer quotes from the whole text.
        text = string_node.text.decode()
        if len(text) >= 2 and text[0] in ("'", '"', "`") and text[-1] in ("'", '"', "`"):
            return text[1:-1]
        return text

    @staticmethod
    def _build_function_signature(node: Node, name: str) -> str:
        """Build a human-readable signature line for a function-like node.

        Includes the parameter list and return type (if present).
        """
        params_text = ""
        return_type = ""

        for child in node.children:
            if child.type == "formal_parameters":
                params_text = child.text.decode()
            elif child.type == "type_annotation":
                return_type = child.text.decode()

        sig = f"{name}{params_text}"
        if return_type:
            sig += return_type
        return sig

    @staticmethod
    def _find_parent_class_name(node: Node) -> str:
        """Walk up the tree to find the enclosing class or object-literal name.

        Handles both ``class Foo { method() {} }`` and the common TS/JS
        pattern ``const Foo = { method() {} }`` where an object literal
        acts as a class-like namespace.  Members of any other object literal
        (call argument, returned, nested under a key) are named by
        :meth:`_object_owner`.
        """
        if node.parent is not None and node.parent.type == "object":
            owner = TypeScriptParser._object_owner(node.parent)
            if owner is not None and owner[0]:
                return owner[0]
        current = node.parent
        while current is not None:
            if current.type == "class_declaration":
                name_node = current.child_by_field_name("name")
                if name_node is not None:
                    return name_node.text.decode()
            elif current.type == "variable_declarator":
                # const Foo = { method() {} } — the object literal is the value
                value_node = current.child_by_field_name("value")
                if value_node is not None and value_node.type == "object":
                    name_node = current.child_by_field_name("name")
                    if name_node is not None:
                        return name_node.text.decode()
            current = current.parent
        return ""
