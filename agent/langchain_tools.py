"""Bridge existing builtin tools to LangChain tool format for use with LangGraph."""

from __future__ import annotations

import datetime
import math

from langchain_core.tools import tool

from .builtin_tools import get_rag_store


@tool
def get_current_time() -> str:
    """Get the current date and time."""
    now = datetime.datetime.now()
    return now.strftime("%Y-%m-%d %H:%M:%S (%A)")


@tool
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression (e.g. '2 + 3 * 4'). Supports basic arithmetic."""
    allowed_names = {k: v for k, v in math.__dict__.items() if not k.startswith("_")}
    allowed_names.update({"abs": abs, "round": round, "int": int, "float": float})
    try:
        result = eval(expression, {"__builtins__": {}}, allowed_names)  # noqa: S307
        return str(result)
    except Exception as exc:
        return f"Error: {exc}"


@tool
def unit_convert(value: float, from_unit: str, to_unit: str) -> str:
    """Convert between common units. Supports length (km/mi/m/ft), weight (kg/lb), and temperature (C/F)."""
    conversions: dict[tuple[str, str], callable] = {
        ("km", "mi"): lambda v: v * 0.621371,
        ("mi", "km"): lambda v: v * 1.60934,
        ("m", "ft"): lambda v: v * 3.28084,
        ("ft", "m"): lambda v: v * 0.3048,
        ("kg", "lb"): lambda v: v * 2.20462,
        ("lb", "kg"): lambda v: v * 0.453592,
        ("C", "F"): lambda v: v * 9 / 5 + 32,
        ("F", "C"): lambda v: (v - 32) * 5 / 9,
    }
    key = (from_unit.strip(), to_unit.strip())
    fn = conversions.get(key)
    if fn is None:
        return f"Unsupported conversion: {from_unit} -> {to_unit}"
    result = fn(float(value))
    return f"{value} {from_unit} = {result:.4f} {to_unit}"


@tool
def search_knowledge_base(query: str) -> str:
    """Search the knowledge base for information relevant to a query. Use this when the user asks about documents or topics that may be in the knowledge base."""
    store = get_rag_store()
    return store.search(query)


ALL_TOOLS = [get_current_time, calculate, unit_convert, search_knowledge_base]
