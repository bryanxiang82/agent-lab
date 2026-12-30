"""The tool-calling environment for reinforcement learning, without the app.

Rollouts run inside the training process (vLLM and training don't fit on one
8 GB GPU together), so the model's tool calls are executed here. The tools
behave like agent-lab's (agent/builtin_tools.py), and the system prompt and
tool schemas are taken from recorded agent-lab conversations, so the model sees
exactly what it sees in the app.
"""

from __future__ import annotations

import datetime
import json
import math
import re

TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def _calculate(expression: str) -> str:
    allowed = {k: v for k, v in math.__dict__.items() if not k.startswith("_")}
    allowed.update({"abs": abs, "round": round, "int": int, "float": float})
    try:
        return str(eval(expression, {"__builtins__": {}}, allowed))  # noqa: S307 — as in agent-lab
    except Exception as exc:  # noqa: BLE001
        return f"Error: {exc}"


_CONVERSIONS = {
    ("km", "mi"): lambda v: v * 0.621371, ("mi", "km"): lambda v: v * 1.60934,
    ("m", "ft"): lambda v: v * 3.28084, ("ft", "m"): lambda v: v * 0.3048,
    ("kg", "lb"): lambda v: v * 2.20462, ("lb", "kg"): lambda v: v * 0.453592,
    ("C", "F"): lambda v: v * 9 / 5 + 32, ("F", "C"): lambda v: (v - 32) * 5 / 9,
}


def _unit_convert(value: float, from_unit: str, to_unit: str) -> str:
    fn = _CONVERSIONS.get((from_unit.strip(), to_unit.strip()))
    if fn is None:
        return f"Unsupported conversion: {from_unit} -> {to_unit}"
    return f"{value} {from_unit} = {fn(float(value)):.4f} {to_unit}"


def _get_current_time() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S (%A)")


TOOLS = {"calculate": _calculate, "unit_convert": _unit_convert, "get_current_time": _get_current_time}


def run_tool(name: str, args: dict) -> str:
    fn = TOOLS.get(name)
    if fn is None:
        return json.dumps({"error": f"unknown tool: {name}"})
    try:
        return fn(**args)
    except Exception as exc:  # noqa: BLE001 — like agent-lab's ToolRegistry.call
        return json.dumps({"error": str(exc)})


def parse_turn(text: str) -> tuple[str, list[dict]]:
    """Generated assistant text -> (visible content, [{"name", "args"}])."""
    calls = []
    for raw in TOOL_CALL.findall(text):
        try:
            data = json.loads(raw)
            args = data.get("arguments") or {}
            calls.append({"name": str(data.get("name", "")), "args": args if isinstance(args, dict) else {}})
        except json.JSONDecodeError:
            calls.append({"name": "", "args": {}})  # malformed: counts as a wrong call
    content = TOOL_CALL.sub("", text).strip()
    return content, calls


def reward(score: dict) -> float:
    """Partial credit, so a group can tell 'right answer, no tool' from 'nothing right'."""
    return 0.3 * score["tool_ok"] + 0.3 * score["args_ok"] + 0.4 * score["answer_ok"]
