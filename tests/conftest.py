from __future__ import annotations

import pytest

from agent.tools import ToolDef, ToolParam, ToolRegistry


@pytest.fixture
def tmp_db(tmp_path) -> str:
    return str(tmp_path / "memory.db")


@pytest.fixture
def registry() -> ToolRegistry:
    """An isolated registry with one simple tool, so tests don't depend on builtins."""
    reg = ToolRegistry()
    reg.register(ToolDef(
        name="add",
        description="Add two integers",
        params=[
            ToolParam(name="a", json_type="integer"),
            ToolParam(name="b", json_type="integer"),
        ],
        func=lambda a, b: str(a + b),
    ))
    return reg
