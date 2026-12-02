"""Tests for TypeScript/TSX parser extensions — JSX, re-exports, callbacks."""

from __future__ import annotations

from pathlib import Path

from synaptiq.core.parsers.typescript import TypeScriptParser

# ---------------------------------------------------------------------------
# JSX element references (Fix 1)
# ---------------------------------------------------------------------------


class TestJsxElementReferences:
    """JSX usage of components should emit CallInfo entries."""

    def test_self_closing_jsx_emits_call(self) -> None:
        parser = TypeScriptParser(dialect="tsx")
        result = parser.parse(
            'const App = () => <MyComponent prop="value" />;',
            "App.tsx",
        )

        call_names = [c.name for c in result.calls]
        assert "MyComponent" in call_names

    def test_opening_jsx_emits_call(self) -> None:
        parser = TypeScriptParser(dialect="tsx")
        result = parser.parse(
            "const App = () => <MyComponent>child</MyComponent>;",
            "App.tsx",
        )

        call_names = [c.name for c in result.calls]
        assert "MyComponent" in call_names

    def test_lowercase_jsx_tag_skipped(self) -> None:
        parser = TypeScriptParser(dialect="tsx")
        result = parser.parse(
            "const App = () => <div className='x'>text</div>;",
            "App.tsx",
        )

        call_names = [c.name for c in result.calls]
        assert "div" not in call_names

    def test_member_expression_jsx(self) -> None:
        parser = TypeScriptParser(dialect="tsx")
        result = parser.parse(
            "const App = () => <Foo.Bar />;",
            "App.tsx",
        )

        matching = [c for c in result.calls if c.name == "Bar"]
        assert len(matching) == 1
        assert matching[0].receiver == "Foo"


# ---------------------------------------------------------------------------
# JSX attribute callbacks (Fix 2)
# ---------------------------------------------------------------------------


class TestJsxAttributeCallbacks:
    """JSX expression references like {handleClick} should emit CallInfo."""

    def test_jsx_expression_identifier(self) -> None:
        parser = TypeScriptParser(dialect="tsx")
        result = parser.parse(
            "const App = () => <button onClick={handleClick}>Go</button>;",
            "App.tsx",
        )

        call_names = [c.name for c in result.calls]
        assert "handleClick" in call_names

    def test_jsx_expression_member(self) -> None:
        parser = TypeScriptParser(dialect="tsx")
        result = parser.parse(
            "const App = () => <button onClick={handlers.onClick}>Go</button>;",
            "App.tsx",
        )

        matching = [c for c in result.calls if c.name == "onClick"]
        assert len(matching) >= 1
        assert matching[0].receiver == "handlers"


# ---------------------------------------------------------------------------
# Export default identifier (Fix 4)
# ---------------------------------------------------------------------------


class TestExportDefaultIdentifier:
    """export default Foo should add Foo to exports."""

    def test_export_default_identifier(self) -> None:
        parser = TypeScriptParser(dialect="typescript")
        result = parser.parse(
            "function MyComponent() {}\nexport default MyComponent;",
            "component.ts",
        )

        assert "MyComponent" in result.exports

    def test_export_default_function(self) -> None:
        parser = TypeScriptParser(dialect="typescript")
        result = parser.parse(
            "export default function handler() { return 1; }",
            "handler.ts",
        )

        assert "handler" in result.exports


# ---------------------------------------------------------------------------
# Re-exports and barrel files (Fix 6)
# ---------------------------------------------------------------------------


class TestReExports:
    """Re-export statements should emit ImportInfo entries."""

    def test_named_re_export(self) -> None:
        parser = TypeScriptParser(dialect="typescript")
        result = parser.parse(
            "export { Foo, Bar } from './module';",
            "index.ts",
        )

        # Should have exports
        assert "Foo" in result.exports
        assert "Bar" in result.exports

        # Should also have an import for the re-exported module
        re_import = [i for i in result.imports if i.module == "./module"]
        assert len(re_import) == 1
        assert "Foo" in re_import[0].names
        assert "Bar" in re_import[0].names
        assert re_import[0].is_relative is True

    def test_wildcard_re_export(self) -> None:
        parser = TypeScriptParser(dialect="typescript")
        result = parser.parse(
            "export * from './utils';",
            "index.ts",
        )

        re_import = [i for i in result.imports if i.module == "./utils"]
        assert len(re_import) == 1
        assert re_import[0].names == []  # wildcard has no specific names
        assert re_import[0].is_relative is True


# ---------------------------------------------------------------------------
# Object property callbacks (Fix 7)
# ---------------------------------------------------------------------------


class TestObjectPropertyCallbacks:
    """Object properties with identifier values should emit CallInfo."""

    def test_pair_callback(self) -> None:
        parser = TypeScriptParser(dialect="typescript")
        result = parser.parse(
            "const config = { onSuccess: handleSuccess, retries: 3 };",
            "config.ts",
        )

        call_names = [c.name for c in result.calls]
        assert "handleSuccess" in call_names

    def test_shorthand_property(self) -> None:
        parser = TypeScriptParser(dialect="typescript")
        result = parser.parse(
            "const obj = { handleClick, doThing };",
            "handlers.ts",
        )

        call_names = [c.name for c in result.calls]
        assert "handleClick" in call_names
        assert "doThing" in call_names


# ---------------------------------------------------------------------------
# Dynamic import() (Fix 8)
# ---------------------------------------------------------------------------


class TestDynamicImport:
    """Dynamic import() should emit ImportInfo."""

    def test_dynamic_import_emits_import_info(self) -> None:
        parser = TypeScriptParser(dialect="typescript")
        result = parser.parse(
            "const mod = import('./Component');",
            "lazy.ts",
        )

        matching = [i for i in result.imports if i.module == "./Component"]
        assert len(matching) == 1
        assert matching[0].is_relative is True


# ---------------------------------------------------------------------------
# Object literal class_name resolution
# ---------------------------------------------------------------------------


class TestObjectLiteralClassName:
    """Methods in object literals should get the variable name as class_name."""

    def test_object_literal_method_has_class_name(self) -> None:
        parser = TypeScriptParser(dialect="typescript")
        result = parser.parse(
            "const EmailService = {\n  sendOTP() { return true; }\n};",
            "service.ts",
        )

        methods = [s for s in result.symbols if s.kind == "method"]
        assert len(methods) == 1
        assert methods[0].name == "sendOTP"
        assert methods[0].class_name == "EmailService"

    def test_class_method_still_works(self) -> None:
        parser = TypeScriptParser(dialect="typescript")
        result = parser.parse(
            "class Pool {\n  acquire() { return null; }\n}",
            "pool.ts",
        )

        methods = [s for s in result.symbols if s.kind == "method"]
        assert len(methods) == 1
        assert methods[0].name == "acquire"
        assert methods[0].class_name == "Pool"


# ---------------------------------------------------------------------------
# Variable type inference (VarTypeInfo)
# ---------------------------------------------------------------------------


class TestVariableTypeInference:
    """Variable-to-type mappings are extracted from new_expression and type annotations."""

    def test_new_expression_produces_var_type_info(self) -> None:
        parser = TypeScriptParser(dialect="typescript")
        result = parser.parse(
            "const pool = new Pool();",
            "db.ts",
        )

        assert len(result.variable_types) == 1
        vt = result.variable_types[0]
        assert vt.var_name == "pool"
        assert vt.type_name == "Pool"

    def test_type_annotation_produces_var_type_info(self) -> None:
        parser = TypeScriptParser(dialect="typescript")
        result = parser.parse(
            "const config: AppConfig = loadConfig();",
            "config.ts",
        )

        matching = [vt for vt in result.variable_types if vt.var_name == "config"]
        assert len(matching) == 1
        assert matching[0].type_name == "AppConfig"

    def test_builtin_type_annotation_not_recorded(self) -> None:
        parser = TypeScriptParser(dialect="typescript")
        result = parser.parse(
            "const count: number = 42;",
            "counter.ts",
        )

        # number is a builtin type — should not produce VarTypeInfo
        assert len(result.variable_types) == 0

    def test_new_and_annotation_both_recorded(self) -> None:
        parser = TypeScriptParser(dialect="typescript")
        result = parser.parse(
            "const pool: Pool = new Pool();\nconst cfg: Config = {};",
            "setup.ts",
        )

        names = {vt.var_name for vt in result.variable_types}
        assert "pool" in names
        assert "cfg" in names


# ---------------------------------------------------------------------------
# Function-valued object properties
# ---------------------------------------------------------------------------

_FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "ts_object_properties"


def _methods(result) -> dict:
    return {f"{s.class_name}.{s.name}": s for s in result.symbols if s.kind == "method"}


class TestObjectPropertyFunctions:
    """A ``pair`` whose value is a function becomes a method symbol."""

    def test_arrow_property_in_call_argument_becomes_method(self) -> None:
        source = (_FIXTURE_DIR / "packages/auth/plugin.ts").read_text()
        result = TypeScriptParser().parse(source, "packages/auth/plugin.ts")

        methods = _methods(result)
        # Owner is the variable the call result is assigned to, not the callee.
        on_event = methods["plugin.onEvent"]
        assert (on_event.start_line, on_event.end_line) == (11, 19)
        assert on_event.properties == {"object_property": True, "escapes": True, "cols": [4, 5]}
        # Nested object: the owner is the enclosing pair key.
        assert methods["subscription.authorizeReference"].properties["escapes"] is True

    def test_function_expression_property_becomes_method(self) -> None:
        result = TypeScriptParser().parse(
            "export const hooks = {\n  fnExpr: function () {\n    helper();\n  },\n};\n",
            "hooks.ts",
        )
        assert _methods(result)["hooks.fnExpr"].signature == "fnExpr()"

    def test_builder_call_property_becomes_method(self) -> None:
        source = (_FIXTURE_DIR / "apps/server/billing.ts").read_text()
        result = TypeScriptParser().parse(source, "apps/server/billing.ts")

        methods = _methods(result)
        get_pricing = methods["billingRouter.getCurrentPricing"]
        assert (get_pricing.start_line, get_pricing.end_line) == (9, 14)
        # A builder procedure with a call-free resolver is still a symbol.
        assert "billingRouter.getStripeBillingStatus" in methods

    def test_array_element_pair_functions_not_symbols(self) -> None:
        source = (_FIXTURE_DIR / "scripts/scenarios.ts").read_text()
        result = TypeScriptParser().parse(source, "scripts/scenarios.ts")
        assert not any(s.name == "run" for s in result.symbols)

        nested = TypeScriptParser().parse(
            "export const cfg = [{ inner: { run: () => go() } }];\n", "n.ts"
        )
        assert not any(s.name == "run" for s in nested.symbols)

        plugin = TypeScriptParser().parse(
            (_FIXTURE_DIR / "packages/auth/plugin.ts").read_text(), "plugin.ts"
        )
        assert not any(s.name in ("handler", "matcher") for s in plugin.symbols)

    def test_non_escaping_object_property_not_marked_escaping(self) -> None:
        result = TypeScriptParser().parse(
            "const local = {\n  compute: () => helper(),\n};\n", "local.ts"
        )
        assert _methods(result)["local.compute"].properties == {
            "object_property": True,
            "cols": [2, 25],
        }

    def test_returned_object_owner_is_enclosing_function(self) -> None:
        result = TypeScriptParser().parse(
            "function makeHooks() {\n  return { onDone: () => finish() };\n}\n",
            "make.ts",
        )
        assert _methods(result)["makeHooks.onDone"].properties["escapes"] is True

    def test_identifier_and_data_values_not_symbols(self) -> None:
        result = TypeScriptParser().parse(
            "export const cfg = { onSuccess: handleSuccess, retries: 3, "
            "[computed]: () => x(), 'a-b': () => y(), limit: debounce(() => z(), 5), "
            "ids: rows.map((r) => r.id), ready: load().then(() => done()) };",
            "cfg.ts",
        )
        assert [s for s in result.symbols if s.kind == "method"] == []

    def test_shorthand_method_in_escaping_object_marked(self) -> None:
        result = TypeScriptParser().parse(
            "export const hooks = {\n  shorthand(x: number) {\n    return x;\n  },\n};\n",
            "hooks.ts",
        )
        assert _methods(result)["hooks.shorthand"].properties == {"escapes": True, "cols": [2, 3]}

    def test_class_method_owner_unchanged(self) -> None:
        result = TypeScriptParser().parse(
            "class S {\n  run() {\n    reg({ onDone: () => this.finish() });\n  }\n"
            "  finish() {}\n}\n",
            "s.ts",
        )
        methods = _methods(result)
        assert {"S.run", "S.finish"} <= set(methods)
        assert methods["S.run"].properties == {}

    def test_escape_by_name_is_scoped(self) -> None:
        """``lib(x)`` makes ``x`` escape only inside the scope that declares it."""
        result = TypeScriptParser().parse(
            "function a() {\n  const x = { run: () => go() };\n  return 1;\n}\n"
            "function b() {\n  const x = 2;\n  lib(x);\n}\n"
            "function c() {\n  const y = { run: () => go() };\n  lib(y);\n}\n",
            "scoped.ts",
        )
        methods = _methods(result)
        assert "escapes" not in methods["x.run"].properties
        assert methods["y.run"].properties["escapes"] is True
        assert not any("_escapes_by_name" in s.properties for s in result.symbols)
