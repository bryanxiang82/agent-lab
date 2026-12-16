"""Bridge tests against the real mcp_server.py, launched as a stdio subprocess."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from agent.mcp_client import MCPBridge

ROOT = Path(__file__).resolve().parent.parent


def write_config(path: Path, servers: dict) -> Path:
    path.write_text(json.dumps({"mcpServers": servers}), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def bridge(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("mcp")
    config = write_config(tmp / "mcp_servers.json", {
        "lab": {
            "command": sys.executable,
            "args": [str(ROOT / "mcp_server.py")],
            "env": {"AGENT_LAB_MEMORY_DB": str(tmp / "memory.db")},
            "include_tools": ["calculate", "unit_convert", "remember_fact"],
            "approve_tools": ["remember_fact"],
            "tool_notes": {"calculate": "Use Python syntax."},
        },
        "broken": {"command": "definitely-not-a-real-command-xyz"},
    })
    with MCPBridge(config, cwd=ROOT) as b:
        yield b


def tools_by_name(bridge: MCPBridge) -> dict:
    return {t.name: t for t in bridge.tools}


def test_tools_are_prefixed_and_filtered(bridge):
    assert set(tools_by_name(bridge)) == {"lab_calculate", "lab_unit_convert", "lab_remember_fact"}
    assert bridge.servers["lab"] == ["calculate", "unit_convert", "remember_fact"]


def test_approval_policy_and_notes(bridge):
    tools = tools_by_name(bridge)
    assert tools["lab_remember_fact"].requires_approval is True
    assert tools["lab_calculate"].requires_approval is False
    assert tools["lab_calculate"].description.endswith("\nUse Python syntax.")


def test_mcp_output_is_untrusted_by_default_and_approval_tools_are_sensitive(bridge):
    tools = tools_by_name(bridge)
    assert all(t.untrusted_output for t in tools.values())
    assert tools["lab_remember_fact"].sensitive is True
    assert tools["lab_calculate"].sensitive is False


def test_broken_server_is_skipped(bridge):
    assert "broken" not in bridge.servers


def test_schema_is_passed_through(bridge):
    schema = tools_by_name(bridge)["lab_unit_convert"].to_ollama_schema()["function"]
    assert schema["name"] == "lab_unit_convert"
    assert schema["parameters"]["properties"]["value"]["type"] == "number"


def test_call_returns_text(bridge):
    assert tools_by_name(bridge)["lab_calculate"].func(expression="6 * 7") == "42"


def test_tool_error_becomes_error_json(bridge):
    result = json.loads(tools_by_name(bridge)["lab_calculate"].func())
    assert "expression" in result["error"]


def test_missing_config_loads_nothing(tmp_path):
    with MCPBridge(tmp_path / "nope.json") as b:
        assert b.tools == []
    with MCPBridge(None) as b:
        assert b.tools == []
