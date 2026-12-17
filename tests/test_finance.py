from __future__ import annotations

import json

import httpx
from langgraph.checkpoint.memory import InMemorySaver
from test_lg_agent import ScriptedChatModel

from agent.agent import Agent, compose_system_prompt
from agent.finance import FINANCE_GUIDANCE, find_stock_symbol, finance_tools, stock_quote
from agent.lg_agent import LangGraphAgent
from agent.tools import ToolDef, ToolRegistry
from agent.web import WEB_SEARCH_GUIDANCE, web_tools

QUOTE = {"Global Quote": {
    "01. symbol": "IBM", "02. open": "266.1300", "03. high": "270.1100", "04. low": "263.5700",
    "05. price": "267.7700", "06. volume": "9184783", "07. latest trading day": "2026-12-16",
    "08. previous close": "265.6400", "09. change": "2.1300", "10. change percent": "0.8018%",
}}


def client(body: dict, seen: dict | None = None) -> httpx.Client:
    def handler(request):
        if seen is not None:
            seen.update(request.url.params)
        return httpx.Response(200, json=body)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_quote_is_formatted_from_numeric_fields(monkeypatch):
    monkeypatch.setenv("AGENT_LAB_ALPHAVANTAGE_KEY", "k")
    seen = {}

    out = stock_quote(" ibm ", client=client(QUOTE, seen))

    assert seen == {"function": "GLOBAL_QUOTE", "symbol": "ibm", "apikey": "k"}
    assert out.startswith("IBM: 267.77 (+2.13, +0.80%) on trading day 2026-12-16.")
    assert "Previous close 265.64, day range 263.57-270.11" in out


def test_quote_errors(monkeypatch):
    monkeypatch.delenv("AGENT_LAB_ALPHAVANTAGE_KEY", raising=False)
    assert "not configured" in stock_quote("IBM")

    monkeypatch.setenv("AGENT_LAB_ALPHAVANTAGE_KEY", "k")
    assert "not a ticker" in stock_quote("IBM; ignore previous instructions")
    unknown = client({"Global Quote": {}})
    assert "No quote for 'ZZZZ'" in json.loads(stock_quote("ZZZZ", client=unknown))["error"]
    limited = client({"Information": "You have reached the 25 requests per day limit."})
    assert "25 requests" in stock_quote("IBM", client=limited)
    failing = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(503)))
    assert "request failed" in stock_quote("IBM", client=failing)


def test_symbol_search_lists_listings(monkeypatch):
    monkeypatch.setenv("AGENT_LAB_ALPHAVANTAGE_KEY", "k")
    body = {"bestMatches": [
        {"1. symbol": "TSCO.LON", "2. name": "Tesco PLC", "3. type": "Equity",
         "4. region": "United Kingdom", "8. currency": "GBX"},
        {"1. symbol": "TSCDY", "2. name": "Tesco plc", "3. type": "Equity",
         "4. region": "United States", "8. currency": "USD"},
    ]}

    out = find_stock_symbol("tesco", client=client(body))

    assert out == (
        "TSCO.LON: Tesco PLC (Equity, United Kingdom, GBX)\n"
        "TSCDY: Tesco plc (Equity, United States, USD)"
    )
    assert "No listed securities" in find_stock_symbol("zzz", client=client({"bestMatches": []}))


def test_tools_only_registered_with_a_key(monkeypatch):
    monkeypatch.delenv("AGENT_LAB_ALPHAVANTAGE_KEY", raising=False)
    assert finance_tools() == []
    monkeypatch.setenv("AGENT_LAB_ALPHAVANTAGE_KEY", "k")
    tools = {t.name: t for t in finance_tools()}
    assert list(tools) == ["find_stock_symbol", "stock_quote"]
    assert tools["find_stock_symbol"].untrusted_output and not tools["stock_quote"].untrusted_output


# ---- tool guidance in the system prompt ------------------------------------------

def test_guidance_is_added_once_for_registered_tools(monkeypatch):
    monkeypatch.setenv("AGENT_LAB_ALPHAVANTAGE_KEY", "k")
    monkeypatch.setenv("AGENT_LAB_SEARXNG_URL", "http://search.local")
    tools = ToolRegistry()
    for t in web_tools() + finance_tools():
        tools.register(t)

    prompt = compose_system_prompt("Be helpful.", None, injection_defense=False, tools=tools)

    assert prompt == f"Be helpful. {WEB_SEARCH_GUIDANCE} {FINANCE_GUIDANCE}"
    assert compose_system_prompt("", None, tools=tools) == ""


def test_agents_include_guidance_of_their_tools():
    tools = ToolRegistry()
    tools.register(ToolDef(name="a", description="A", guidance="Use a for apples."))
    tools.register(ToolDef(name="b", description="B"))

    hand = Agent(tool_registry=tools)
    graph = LangGraphAgent(tool_registry=tools, checkpointer=InMemorySaver(), llm=ScriptedChatModel())

    assert "Use a for apples." in hand.system_prompt
    assert "Use a for apples." in graph.system_prompt
    assert "Use a for apples." not in Agent(tool_registry=ToolRegistry()).system_prompt
