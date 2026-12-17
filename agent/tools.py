"""Tool registry — register Python functions as agent-callable tools."""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass, field
from typing import Any, Callable, get_type_hints

# ---- type mapping for JSON Schema ----------------------------------------

_PY_TO_JSON_TYPE = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


def _python_type_to_json(py_type: type) -> str:
    return _PY_TO_JSON_TYPE.get(py_type, "string")


# ---- data classes ---------------------------------------------------------

@dataclass
class ToolParam:
    name: str
    description: str = ""
    json_type: str = "string"
    required: bool = True


@dataclass
class ToolDef:
    name: str
    description: str
    params: list[ToolParam] = field(default_factory=list)
    func: Callable[..., Any] | None = None
    # A ready-made JSON Schema for the parameters (e.g. from an MCP server);
    # when set, it is used instead of building one from `params`.
    schema: dict | None = None
    # The agent pauses and asks the user before running this tool.
    requires_approval: bool = False
    # Results may contain text from outside the conversation (documents,
    # files, other systems), which could carry prompt-injection attempts.
    untrusted_output: bool = False
    # Changes saved state; needs approval once untrusted content was read.
    sensitive: bool = False
    # When and how to use the tool, added to the system prompt of agents that
    # have it. Small models follow the system prompt more reliably than tool
    # descriptions, e.g. to search instead of refusing questions about today.
    guidance: str = ""

    def to_ollama_schema(self) -> dict:
        """Convert to the Ollama / OpenAI function-calling tool schema."""
        if self.schema is not None:
            return {
                "type": "function",
                "function": {
                    "name": self.name,
                    "description": self.description,
                    "parameters": self.schema,
                },
            }
        properties: dict[str, dict] = {}
        required: list[str] = []
        for p in self.params:
            properties[p.name] = {"type": p.json_type, "description": p.description}
            if p.required:
                required.append(p.name)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            },
        }


# ---- registry -------------------------------------------------------------

class ToolRegistry:
    """Collects tool definitions and dispatches calls by name."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDef] = {}

    def register(self, tool_def: ToolDef) -> None:
        self._tools[tool_def.name] = tool_def

    def get(self, name: str) -> ToolDef | None:
        return self._tools.get(name)

    def copy(self) -> ToolRegistry:
        """A new registry with the same tools, safe to extend per agent."""
        new = ToolRegistry()
        new._tools = dict(self._tools)
        return new

    def list_schemas(self) -> list[dict]:
        return [t.to_ollama_schema() for t in self._tools.values()]

    def guidance(self) -> list[str]:
        """The tools' usage instructions, without duplicates."""
        return list(dict.fromkeys(t.guidance for t in self._tools.values() if t.guidance))

    def call(self, name: str, arguments: dict[str, Any]) -> str:
        """Execute a registered tool and return the result as a string."""
        tool_def = self._tools.get(name)
        if tool_def is None:
            return json.dumps({"error": f"unknown tool: {name}"})
        if tool_def.func is None:
            return json.dumps({"error": f"tool '{name}' has no implementation"})
        try:
            result = tool_def.func(**arguments)
            return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
        except Exception as exc:
            return json.dumps({"error": str(exc)})


# ---- decorator convenience ------------------------------------------------

_DEFAULT_REGISTRY = ToolRegistry()


def tool(
    description: str,
    param_descriptions: dict[str, str] | None = None,
    untrusted_output: bool = False,
    sensitive: bool = False,
):
    """Decorator that registers a function as a tool in the default registry.

    Usage::

        @tool("Get the current weather for a city")
        def get_weather(city: str) -> str:
            ...
    """
    param_descriptions = param_descriptions or {}

    def decorator(func: Callable) -> Callable:
        sig = inspect.signature(func)
        # get_type_hints resolves string annotations produced by
        # `from __future__ import annotations`; __annotations__ would not.
        hints = get_type_hints(func)
        params: list[ToolParam] = []
        for pname, p in sig.parameters.items():
            params.append(
                ToolParam(
                    name=pname,
                    description=param_descriptions.get(pname, ""),
                    json_type=_python_type_to_json(hints.get(pname, str)),
                    required=p.default is inspect.Parameter.empty,
                )
            )
        td = ToolDef(
            name=func.__name__,
            description=description,
            params=params,
            func=func,
            untrusted_output=untrusted_output,
            sensitive=sensitive,
        )
        _DEFAULT_REGISTRY.register(td)
        return func

    return decorator


def get_default_registry() -> ToolRegistry:
    return _DEFAULT_REGISTRY
