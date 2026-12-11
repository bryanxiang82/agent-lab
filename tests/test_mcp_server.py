from __future__ import annotations

import pytest
from mcp import Client

import mcp_server

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def fresh_memory(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_LAB_MEMORY_DB", str(tmp_path / "memory.db"))
    monkeypatch.setattr(mcp_server, "_memory", None)
    yield
    if mcp_server._memory is not None:
        mcp_server._memory.close()


def text_of(result) -> str:
    return "\n".join(block.text for block in result.content)


async def test_lists_expected_tools():
    async with Client(mcp_server.mcp) as client:
        names = {t.name for t in (await client.list_tools()).tools}

    assert names == {
        "get_current_time", "calculate", "unit_convert",
        "search_knowledge_base", "remember_fact", "list_facts",
    }


async def test_tool_schemas_come_from_type_hints():
    async with Client(mcp_server.mcp) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}

    props = tools["unit_convert"].input_schema["properties"]
    assert props["value"]["type"] == "number"
    assert tools["unit_convert"].input_schema["required"] == ["value", "from_unit", "to_unit"]
    assert tools["calculate"].description.startswith("Evaluate a mathematical expression")


async def test_call_tool_and_bad_arguments():
    async with Client(mcp_server.mcp) as client:
        ok = await client.call_tool("calculate", {"expression": "2 ** 10"})
        bad = await client.call_tool("calculate", {})

    assert not ok.is_error and text_of(ok) == "1024"
    assert bad.is_error and "expression" in text_of(bad)


async def test_facts_round_trip(fresh_memory):
    async with Client(mcp_server.mcp) as client:
        first = await client.call_tool("remember_fact", {"fact": "Prefers Go"})
        again = await client.call_tool("remember_fact", {"fact": "prefers go"})
        listed = await client.call_tool("list_facts", {})

    assert text_of(first) == "Saved: Prefers Go"
    assert text_of(again).startswith("Already known")
    assert "Prefers Go" in text_of(listed)


async def test_docs_resources():
    async with Client(mcp_server.mcp) as client:
        index = await client.read_resource("docs://index")
        doc = await client.read_resource("docs://sample.txt")
        with pytest.raises(Exception):
            await client.read_resource("docs://missing.txt")

    assert "sample.txt" in index.contents[0].text.splitlines()
    assert doc.contents[0].text.startswith("Agent Lab Project Overview")


async def test_ask_docs_prompt():
    async with Client(mcp_server.mcp) as client:
        prompt = await client.get_prompt("ask_docs", {"question": "Which vector store?"})

    text = prompt.messages[0].content.text
    assert "search_knowledge_base" in text and "Which vector store?" in text
