from __future__ import annotations

import json

from agent.builtin_tools import calculate, unit_convert
from agent.tools import ToolDef, ToolRegistry, get_default_registry, tool


def test_decorator_builds_schema_from_type_hints():
    @tool("Greet someone", param_descriptions={"name": "Who to greet"})
    def _test_greet(name: str, times: int = 1) -> str:
        return name * times

    try:
        td = get_default_registry().get("_test_greet")
        schema = td.to_ollama_schema()["function"]
        props = schema["parameters"]["properties"]

        assert schema["description"] == "Greet someone"
        assert props["name"] == {"type": "string", "description": "Who to greet"}
        assert props["times"]["type"] == "integer"
        assert schema["parameters"]["required"] == ["name"]
    finally:
        get_default_registry()._tools.pop("_test_greet", None)


def test_call_returns_tool_result(registry):
    assert registry.call("add", {"a": 2, "b": 3}) == "5"


def test_call_unknown_tool_returns_error_json(registry):
    result = json.loads(registry.call("nope", {}))
    assert "unknown tool" in result["error"]


def test_call_reports_exceptions_as_error_json():
    reg = ToolRegistry()
    reg.register(ToolDef(name="boom", description="", func=lambda: 1 / 0))
    result = json.loads(reg.call("boom", {}))
    assert "division by zero" in result["error"]


def test_call_serializes_non_string_results():
    reg = ToolRegistry()
    reg.register(ToolDef(name="info", description="", func=lambda: {"ok": True}))
    assert json.loads(reg.call("info", {})) == {"ok": True}


def test_calculate():
    assert calculate("2 ** 10") == "1024"
    assert calculate("sqrt(16)") == "4.0"
    assert calculate("__import__('os')").startswith("Error")


def test_unit_convert():
    assert unit_convert(100, "C", "F") == "100 C = 212.0000 F"
    assert unit_convert(1, "km", "mi").startswith("1 km = 0.6214")
    assert unit_convert(1, "kg", "km").startswith("Unsupported")
