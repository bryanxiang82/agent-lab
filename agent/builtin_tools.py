"""Built-in tools — imported at startup to populate the default registry."""

from __future__ import annotations

import datetime
import math
import os

from dotenv import load_dotenv

from .finance import finance_tools
from .rag import RAGStore, make_llm_reranker, make_llm_translator
from .sandbox import sandbox_tools
from .tools import get_default_registry, tool
from .web import web_tools

# Tool settings (AGENT_LAB_SEARXNG_URL, AGENT_LAB_WEB_PROXY, ...) may live in .env;
# real environment variables take precedence.
load_dotenv(override=False)

_rag_store: RAGStore | None = None


def get_rag_store() -> RAGStore:
    """Lazy-init singleton so the embedding model is only loaded on first use.

    Queries in Chinese/Japanese/Korean are also searched in English translation.
    Set AGENT_LAB_RAG_RERANK=1 to re-rank results with the chat model: better
    first results (hit@1 0.75 -> 0.90 in evals) but about 1.3s slower per search.

    A missing or outdated index is (re)built from docs/ on first use.
    """
    global _rag_store
    if _rag_store is None:
        rerank = os.environ.get("AGENT_LAB_RAG_RERANK") == "1"
        _rag_store = RAGStore(
            reranker=make_llm_reranker() if rerank else None,
            rewriter=make_llm_translator(),
        )
        if not _rag_store.load():
            try:
                _rag_store.ingest()
            except (FileNotFoundError, ValueError):
                pass  # no documents yet; search reports an empty knowledge base
    return _rag_store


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


@tool(
    "Search the knowledge base (the project's documents, including the MCP Python SDK docs) "
    "for passages relevant to a query. Use it for questions about those documents. "
    "Results are numbered passages with their source file; cite the source files you use.",
    param_descriptions={
        "query": "The search query. Include exact names or terms when known.",
    },
    untrusted_output=True,
)
def search_knowledge_base(query: str) -> str:
    store = get_rag_store()
    return store.search(query)


# web_search and fetch_page when SearXNG is configured; stock quotes with an
# Alpha Vantage key; run_python with AGENT_LAB_SANDBOX=docker.
for _optional_tool in web_tools() + finance_tools() + sandbox_tools():
    get_default_registry().register(_optional_tool)

# list_agents / ask_agent for A2A agents: AGENT_LAB_A2A_AGENTS="name=url,name=url".
_a2a_directory = dict(
    entry.split("=", 1) for entry in os.environ.get("AGENT_LAB_A2A_AGENTS", "").split(",") if "=" in entry
)
if _a2a_directory:
    from .a2a import peer_tools

    for _peer_tool in peer_tools(None, {k.strip(): v.strip() for k, v in _a2a_directory.items()}):
        get_default_registry().register(_peer_tool)
