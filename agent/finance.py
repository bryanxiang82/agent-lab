"""Stock quotes from Alpha Vantage (https://www.alphavantage.co).

Enabled when AGENT_LAB_ALPHAVANTAGE_KEY is set; a free key allows 25 requests
a day. Prices come as structured fields, so the agent doesn't have to dig
numbers of unknown date out of search snippets or JavaScript-rendered pages.
"""

from __future__ import annotations

import json
import os
import re

import httpx

from .tools import ToolDef, ToolParam
from .web import internet_client

API_URL = "https://www.alphavantage.co/query"
TIMEOUT = 15.0
SYMBOL_RE = re.compile(r"^[A-Za-z0-9.^=-]{1,20}$")

FINANCE_GUIDANCE = (
    "For stock prices use stock_quote, not web_search. If you are sure of the ticker "
    "symbol, call stock_quote directly; otherwise call find_stock_symbol first, which "
    "lists the company's listings with exchange region and currency. If a company trades "
    "in several places, use the listing the user asked for or its home exchange, and say "
    "which one you report. Give the price with its trading day, and its currency when "
    "known, and note that quotes may be delayed."
)


def alphavantage_key() -> str:
    return os.environ.get("AGENT_LAB_ALPHAVANTAGE_KEY", "")


def _query(params: dict, client: httpx.Client | None) -> dict | str:
    """Call the API; returns the JSON body, or an error message."""
    key = alphavantage_key()
    if not key:
        return "Stock quotes are not configured (AGENT_LAB_ALPHAVANTAGE_KEY)."
    client = client or internet_client(TIMEOUT)
    try:
        response = client.get(API_URL, params={**params, "apikey": key})
        response.raise_for_status()
        data = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        return f"Alpha Vantage request failed: {exc}"
    # Rate limits and key problems come back as HTTP 200 with a message.
    for field in ("Error Message", "Information", "Note"):
        if field in data:
            return f"Alpha Vantage: {data[field]}"
    return data


def find_stock_symbol(company: str, client: httpx.Client | None = None) -> str:
    """Ticker symbols matching a company name, with exchange region and currency."""
    data = _query({"function": "SYMBOL_SEARCH", "keywords": company}, client)
    if isinstance(data, str):
        return json.dumps({"error": data})
    matches = data.get("bestMatches", [])[:6]
    if not matches:
        return f"No listed securities match '{company}'."
    lines = [
        f"{m.get('1. symbol')}: {m.get('2. name')} ({m.get('3. type')}, "
        f"{m.get('4. region')}, {m.get('8. currency')})"
        for m in matches
    ]
    return "\n".join(lines)


def stock_quote(symbol: str, client: httpx.Client | None = None) -> str:
    """The latest quote for a ticker symbol, e.g. AAPL or TSCO.LON."""
    symbol = symbol.strip()
    if not SYMBOL_RE.match(symbol):
        return json.dumps({"error": f"'{symbol}' is not a ticker symbol; use find_stock_symbol."})
    data = _query({"function": "GLOBAL_QUOTE", "symbol": symbol}, client)
    if isinstance(data, str):
        return json.dumps({"error": data})
    quote = data.get("Global Quote") or {}
    try:
        price = float(quote["05. price"])
        change = float(quote["09. change"])
        percent = float(quote["10. change percent"].rstrip("%"))
        previous = float(quote["08. previous close"])
        low, high = float(quote["04. low"]), float(quote["03. high"])
        day = quote["07. latest trading day"]
    except (KeyError, ValueError):
        return json.dumps({"error": f"No quote for '{symbol}'; use find_stock_symbol to get the exact symbol."})
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day):
        day = "unknown"
    return (
        f"{symbol.upper()}: {price:g} ({change:+g}, {percent:+.2f}%) on trading day {day}. "
        f"Previous close {previous:g}, day range {low:g}-{high:g}. "
        "Prices are in the listing's currency and may be delayed. Source: Alpha Vantage."
    )


def finance_tools() -> list[ToolDef]:
    """The stock tools, if an Alpha Vantage key is configured."""
    if not alphavantage_key():
        return []
    return [
        ToolDef(
            name="find_stock_symbol",
            description=(
                "Find the ticker symbols of a company's shares, with exchange region and currency."
            ),
            params=[ToolParam(name="company", description="Company name or part of it")],
            func=lambda company: find_stock_symbol(company),
            # Company names come from a third party.
            untrusted_output=True,
            guidance=FINANCE_GUIDANCE,
        ),
        ToolDef(
            name="stock_quote",
            description=(
                "Get the latest price of a stock by its exact ticker symbol (e.g. AAPL, "
                "TSCO.LON), with change, previous close and trading day."
            ),
            params=[ToolParam(name="symbol", description="Ticker symbol from find_stock_symbol")],
            func=lambda symbol: stock_quote(symbol),
            guidance=FINANCE_GUIDANCE,
        ),
    ]
