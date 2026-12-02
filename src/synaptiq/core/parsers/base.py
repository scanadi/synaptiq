"""Base parser interface and shared data structures.

Defines the intermediate representation produced by language-specific parsers
before the data is mapped into the knowledge graph.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class SymbolInfo:
    """A parsed symbol (function, class, method, etc.)."""

    name: str
    kind: str  # "function", "class", "method", "interface", "type_alias", "enum"
    start_line: int
    end_line: int
    content: str
    signature: str = ""
    class_name: str = ""  # for methods: the owning class
    decorators: list[str] = field(default_factory=list)
    # Extra node properties, merged into the graph node's ``properties``.
    properties: dict[str, object] = field(default_factory=dict)

@dataclass
class ImportInfo:
    """A parsed import statement."""

    module: str  # the module path (e.g., "os.path", "./utils")
    names: list[str] = field(default_factory=list)  # imported names (e.g., ["join", "exists"])
    is_relative: bool = False
    alias: str = ""
    is_reexport: bool = False  # ``export ... from`` (barrel re-export), JS/TS only

@dataclass
class CallInfo:
    """A parsed function call."""

    name: str  # the called function/method name
    line: int
    receiver: str = ""  # for method calls: the object (e.g., "self", "user")
    arguments: list[str] = field(default_factory=list)  # bare identifier arguments (callbacks)
    # Weak references (e.g. object-literal shorthand `{ handleClick }`) only
    # produce CALLS edges when resolved with high confidence — a global
    # fuzzy match on such a name is almost always noise.
    is_weak_ref: bool = False
    # 0-based start column of the call, or -1 when the parser does not record
    # it. Disambiguates calls that share a line with a symbol boundary.
    column: int = -1

@dataclass
class TypeRef:
    """A parsed type annotation reference."""

    name: str  # the type name (e.g., "User", "list", "str")
    kind: str  # "param", "return", "variable"
    line: int
    param_name: str = ""  # for param types: the parameter name

@dataclass
class VarTypeInfo:
    """A variable-to-type mapping inferred from the AST.

    Used for receiver method resolution: ``const pool = new Pool()`` maps
    ``pool`` → ``Pool``, allowing ``pool.acquire()`` to resolve against
    the ``Pool`` class.
    """

    var_name: str
    type_name: str
    line: int

@dataclass
class EndpointInfo:
    """A detected REST API endpoint definition."""

    url_pattern: str  # e.g., "/users/{id}"
    http_method: str  # e.g., "get", "post", "put", "delete", "patch"
    function_name: str  # the handler function/method name
    line: int


@dataclass
class HttpCallInfo:
    """A detected HTTP client call site."""

    url: str  # the URL or URL pattern being called
    http_method: str  # e.g., "get", "post"
    line: int
    receiver: str = ""  # e.g., "requests", "axios", "fetch"


@dataclass
class DispatchCase:
    """A string-keyed ``switch`` case group whose body dispatches calls.

    One entry per case body; stacked empty cases (``case "a": case "b":``)
    contribute their keys to the body that follows them.
    """

    discriminant: str  # normalized switch value, e.g. "e.type"
    prop: str  # last member segment of the discriminant ("type"), "" for a bare name
    keys: list[str]  # string-literal case keys of the group
    start_line: int  # the body-bearing `case` line through its end; calls inside get the keys
    end_line: int
    # The group also holds a ``default:`` or non-string case, so a call in it is
    # also reached unconditionally (labelled direct too).
    also_unkeyed: bool = False
    # 0-based columns of the case start/end; -1 when unknown. They separate
    # several cases written on one line.
    start_col: int = -1
    end_col: int = -1
    # 0-based columns of the case start/end; -1 when unknown. They separate
    # several cases written on one line.
    start_col: int = -1
    end_col: int = -1


@dataclass
class ParseResult:
    """Complete parse result for a single file."""

    symbols: list[SymbolInfo] = field(default_factory=list)
    imports: list[ImportInfo] = field(default_factory=list)
    calls: list[CallInfo] = field(default_factory=list)
    type_refs: list[TypeRef] = field(default_factory=list)
    heritage: list[tuple[str, str, str]] = field(
        default_factory=list
    )  # (class_name, kind, parent_name) where kind is "extends" or "implements"
    exports: list[str] = field(default_factory=list)  # names from __all__ or export statements
    variable_types: list[VarTypeInfo] = field(default_factory=list)
    endpoints: list[EndpointInfo] = field(default_factory=list)
    http_calls: list[HttpCallInfo] = field(default_factory=list)
    dispatch_cases: list[DispatchCase] = field(default_factory=list)
    # String-keyed dispatch, TS/JS only:
    # (line, member identifier, role) for registry-record / handler-map members.
    member_roles: list[tuple[int, str, str]] = field(default_factory=list)
    # (prop, key, line, column) for message literals such as ``{ type: "x" }``.
    message_literals: list[tuple[str, str, int, int]] = field(default_factory=list)
    # (object name, literal key or "", line, column) for ``M[expr]`` subscripts.
    map_reads: list[tuple[str, str, int, int]] = field(default_factory=list)
    # Names of handler maps (``const M = { k: fn }``) defined in the file.
    map_defs: list[str] = field(default_factory=list)

class LanguageParser(ABC):
    """Base interface for language-specific parsers."""

    @abstractmethod
    def parse(self, content: str, file_path: str) -> ParseResult: ...
