# Agent Lab

[![tests](https://github.com/bryanxiang82/agent-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/bryanxiang82/agent-lab/actions/workflows/tests.yml)

A local LLM agent built step by step to learn agent engineering: tool calling,
memory, context management, retrieval (RAG), MCP, human approval of risky
actions, and evaluation. Everything runs on your own machine with
[Ollama](https://ollama.com/) and `qwen3:8b`.

The agent exists in two implementations with the same features and API: a
hand-written loop (`agent/agent.py`) and a [LangGraph](https://github.com/langchain-ai/langgraph)
graph (`agent/lg_agent.py`). Both run the same evaluation suite.

## Features

- **Tool calling**: time, calculator, unit conversion, knowledge-base search, long-term facts.
- **Hybrid RAG**: Markdown/PDF/text documents in `docs/` are chunked by heading or page,
  indexed incrementally, and searched with vector search + BM25 (fused with Reciprocal Rank
  Fusion). Answers cite their source files. Non-English queries are also searched in English.
- **Context management**: runs Ollama with an 8K window (its 4K default silently truncates),
  keeps each request within a token budget, shortens old tool results, and folds old turns
  into a running summary.
- **Memory**: conversations in SQLite; a `remember_fact` tool keeps facts across resets.
- **MCP**: an MCP server (`mcp_server.py`) exposes the tools and documents to clients such as
  Cursor; an MCP client loads tools from other servers (`mcp_servers.json`).
- **Human in the loop**: tools can require approval. The agent pauses before running them;
  pending approvals survive a restart.
- **Streaming API and UI**: FastAPI with Server-Sent Events, and a Streamlit chat UI with
  approve/reject buttons.
- **Observability and evaluation**: per-turn traces (latency, tokens, tools, approvals),
  unit tests with fake models, and rule-based answer and retrieval evaluations on the real model.

## Architecture

```mermaid
graph LR
    UI["Streamlit UI"] --> API["FastAPI server"]
    CLI["CLI"] --> Agent
    API --> Session["SessionManager"] --> Agent
    Agent["Agent (hand-built or LangGraph)"] --> Ollama["Ollama qwen3:8b"]
    Agent --> Tools["Tools"]
    Tools --> RAG["Hybrid RAG over docs/"]
    Tools --> MCP["MCP servers (filesystem, workspace)"]
    Agent --> Context["ContextBuilder (budget, summaries, facts)"]
    Session --> DB[("SQLite: messages, facts, pending approvals")]
    Cursor["Cursor / other MCP clients"] --> Server["mcp_server.py"] --> Tools
```

## Quick start

Requirements: Python 3.13, Node.js 18+, Ollama, about 8 GB of GPU memory.

```bash
ollama pull qwen3:8b
ollama pull nomic-embed-text

python -m venv .venv
.venv\Scripts\activate          # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
npm install                     # filesystem MCP servers used by the agent
```

The knowledge-base index is built from `docs/` automatically on first use.

## Running

```bash
# Command line (add --engine langgraph for the LangGraph version; /graph shows its diagram)
python main.py

# API and web UI, in two terminals
python -m uvicorn server:app --port 8000
python -m streamlit run webui.py
```

API docs are at http://localhost:8000/docs. Key endpoints: `POST /chat`, `POST /chat/stream`,
`GET /sessions/{id}/pending`, `POST /sessions/{id}/approval`, `POST /ingest`.

**Cursor**: `.cursor/mcp.json` registers `mcp_server.py`; enable `agent-lab` in Cursor's MCP settings.

## Testing and evaluation

```bash
python -m pytest                          # unit tests, no model needed (also run in CI)
python evals/run_evals.py                 # 20 answer cases on the real model
python evals/run_evals.py --engine langgraph
python evals/run_retrieval_evals.py       # hit@1 / hit@4 / MRR per retrieval mode
python evals/context_probe.py             # shows Ollama's context truncation
```

Latest results on `qwen3:8b`:

| | Hand-built | LangGraph |
|---|---|---|
| Answer evals passed | 19 / 20 | 19 / 20 |
| Average latency | 4.7 s | 4.5 s |

| Retrieval mode | hit@1 | hit@4 | MRR |
|---|---|---|---|
| vector | 0.60 | 0.90 | 0.75 |
| BM25 | 0.65 | 0.90 | 0.77 |
| hybrid + translation (default) | 0.80 | 0.95 | 0.88 |
| + LLM re-ranking (optional) | 0.85 | 0.95 | 0.90 |

The failing answer case is a known retrieval miss where the question shares almost no words
with the document.

## Configuration

| Environment variable | Effect |
|---|---|
| `AGENT_LAB_RAG_RERANK=1` | Re-rank search results with the chat model (more accurate, ~1 s slower) |
| `AGENT_LAB_MEMORY_DB` | SQLite file for facts used by `mcp_server.py` |
| `AGENT_LAB_FACTS_SESSION` | Session name for facts saved through MCP (default `mcp`) |

MCP servers, which of their tools load, and which need approval are set in `mcp_servers.json`.

## Project layout

```
agent/
  agent.py          hand-built agent loop: tools, approvals, streaming
  lg_agent.py       the same agent on LangGraph (checkpointer + interrupt)
  context.py        token budget, trimming, running summary
  rag.py            chunking, incremental index, BM25, hybrid retrieval
  mcp_client.py     loads tools from MCP servers
  session.py        per-session agents with SQLite persistence
  memory.py         SQLite: messages, facts, pending approvals
  tools.py          tool registry; builtin_tools.py defines the tools
  tracing.py        per-turn traces
main.py             CLI
server.py           FastAPI server
webui.py            Streamlit UI
mcp_server.py       MCP server exposing tools and docs
evals/              answer and retrieval evaluations
tests/              unit tests
docs/               knowledge-base documents (includes MCP Python SDK docs, MIT)
workspace/          the only folder the agent may write to (with approval)
```
