"""Built-in tools — imported at startup to populate the default registry."""

from __future__ import annotations

import datetime
import math

from .tools import tool


@tool(
    "Get the current date and time",
)
def get_current_time() -> str:
    now = datetime.datetime.now()
    return now.strftime("%Y-%m-%d %H:%M:%S (%A)")


@tool(
    "Evaluate a mathematical expression (e.g. '2 + 3 * 4'). Supports basic arithmetic.",
    param_descriptions={"expression": "A mathematical expression to evaluate, e.g. '(3+5)*2'"},
)
def calculate(expression: str) -> str:
    allowed_names = {k: v for k, v in math.__dict__.items() if not k.startswith("_")}
    allowed_names.update({"abs": abs, "round": round, "int": int, "float": float})
    try:
        result = eval(expression, {"__builtins__": {}}, allowed_names)  # noqa: S307
        return str(result)
    except Exception as exc:
        return f"Error: {exc}"


@tool(
    "Convert between common units. Supports length (km/mi/m/ft), weight (kg/lb), and temperature (C/F).",
    param_descriptions={
        "value": "The numeric value to convert",
        "from_unit": "Source unit, e.g. 'km', 'mi', 'kg', 'lb', 'C', 'F'",
        "to_unit": "Target unit",
    },
)
def unit_convert(value: float, from_unit: str, to_unit: str) -> str:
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
