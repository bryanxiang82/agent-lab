from __future__ import annotations

import pytest

from agent.tools import ToolDef, ToolParam, ToolRegistry


@pytest.fixture
def tmp_db(tmp_path) -> str:
    return str(tmp_path / "memory.db")


@pytest.fixture
def registry() -> ToolRegistry:
    """An isolated registry, so tests don't depend on builtins.

    "add" runs freely; "delete_file" needs approval and records its calls in
    registry.deleted.
    """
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
    reg.deleted = []
    reg.register(ToolDef(
        name="delete_file",
        description="Delete a file",
        params=[ToolParam(name="path")],
        func=lambda path: reg.deleted.append(path) or f"deleted {path}",
        requires_approval=True,
    ))
    return reg
