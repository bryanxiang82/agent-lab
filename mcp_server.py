"""MCP server — expose Agent Lab's tools and documents to MCP clients.

Any MCP client (Cursor, Claude Desktop, or agent/mcp_client.py) can launch
this file as a subprocess and talk to it over stdin/stdout:

    .venv\\Scripts\\python.exe mcp_server.py

It exposes:
  - tools:     get_current_time, calculate, unit_convert, search_knowledge_base,
               remember_fact, list_facts
  - resources: docs://index and docs://{name} for the text files in docs/
  - prompt:    ask_docs

stdout carries the protocol, so this process must never print to it.
Logs go to stderr.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
logging.basicConfig(level=logging.WARNING, stream=sys.stderr)

from mcp.server.mcpserver import MCPServer  # noqa: E402
from mcp.server.mcpserver.exceptions import ResourceError  # noqa: E402

import agent.builtin_tools  # noqa: E402,F401 — registers the built-in tools
from agent.memory import MemoryStore  # noqa: E402
from agent.tools import get_default_registry  # noqa: E402

DOCS_DIR = ROOT / "docs"
TEXT_SUFFIXES = {".txt", ".md"}
SHARED_TOOLS = ("get_current_time", "calculate", "unit_convert", "search_knowledge_base")
FACTS_SESSION = os.environ.get("AGENT_LAB_FACTS_SESSION", "mcp")

mcp = MCPServer(
    "agent-lab",
    instructions=(
        "Tools and documents from the Agent Lab project. Use search_knowledge_base "
        "for questions about the project's documents, and remember_fact to save "
        "lasting facts about the user."
    ),
)

_registry = get_default_registry()
for _name in SHARED_TOOLS:
    _tool = _registry.get(_name)
    mcp.add_tool(_tool.func, name=_name, description=_tool.description)


_memory: MemoryStore | None = None


def _get_memory() -> MemoryStore:
    global _memory
    if _memory is None:
        _memory = MemoryStore(os.environ.get("AGENT_LAB_MEMORY_DB", os.path.join("data", "memory.db")))
    return _memory


@mcp.tool()
def remember_fact(fact: str) -> str:
    """Save a lasting fact about the user (name, role, preferences) for later conversations."""
    if _get_memory().add_fact(FACTS_SESSION, fact):
        return f"Saved: {fact}"
    return f"Already known: {fact}"


@mcp.tool()
def list_facts() -> list[str]:
    """List the facts saved about the user."""
    return _get_memory().list_facts(FACTS_SESSION)


def _text_docs() -> list[Path]:
    return sorted(p for p in DOCS_DIR.rglob("*") if p.suffix.lower() in TEXT_SUFFIXES)


@mcp.resource("docs://index", name="docs_index", mime_type="text/plain")
def docs_index() -> str:
    """The text documents available in the knowledge base."""
    return "\n".join(p.name for p in _text_docs())


@mcp.resource("docs://{name}", name="doc", mime_type="text/plain")
def read_doc(name: str) -> str:
    """The full text of one document in docs/."""
    for path in _text_docs():
        if path.name == name:
            return path.read_text(encoding="utf-8")
    raise ResourceError(f"No text document named {name!r} in docs/")


@mcp.prompt()
def ask_docs(question: str) -> str:
    """Answer a question using the project's knowledge base."""
    return (
        "Use the search_knowledge_base tool to find information about the "
        f"following question, then answer it and name the source documents.\n\n{question}"
    )


if __name__ == "__main__":
    mcp.run()
