# Agent Lab

[![tests](https://github.com/bryanxiang82/agent-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/bryanxiang82/agent-lab/actions/workflows/tests.yml)

A local LLM agent built step by step to learn agent engineering: tool calling,
memory, context management, retrieval (RAG), MCP, human approval of risky
actions, and evaluation. Everything runs on your own machine with
[Ollama](https://ollama.com/) and `qwen3:8b`.

The agent exists in three implementations with the same features and API: a
hand-written loop (`agent/agent.py`), a [LangGraph](https://github.com/langchain-ai/langgraph)
graph (`agent/lg_agent.py`), and a multi-agent version where a supervisor delegates to
specialist agents (`agent/multi_agent.py`). All run the same evaluation suite.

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
- **Prompt-injection defense** (`agent/safety.py`): output of tools that return outside text
  (documents, files, MCP servers) is wrapped as untrusted data and scanned for instruction-like
  phrases; once untrusted content was read, state-changing tools need approval.
- **Web search** (optional): `web_search` through a self-hosted [SearXNG](https://docs.searxng.org/)
  and `fetch_page` for reading pages. `fetch_page` only connects to public internet addresses
  (every redirect is checked), so a page cannot steer the agent to internal services.
- **Multi-agent**: a supervisor delegates through `ask_researcher`, `ask_analyst` and
  `ask_writer` tools to specialist subgraphs, each with its own prompt and small tool set.
  Approvals inside a specialist pause the whole graph and survive restarts.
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
    Agent["Agent (hand-built or LangGraph)"] --> Registry["Model registry (models.json)"]
    Registry --> Ollama["Ollama qwen3:8b"]
    Registry --> VLLM["vLLM / OpenAI-compatible servers"]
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
# Command line: --engine hand (default), langgraph, or multi; /graph shows the graph
python main.py

# API and web UI, in two terminals
python -m uvicorn server:app --port 8000
python -m streamlit run webui.py
```

API docs are at http://localhost:8000/docs. Key endpoints: `POST /chat`, `POST /chat/stream`,
`GET /models`, `GET /sessions/{id}/pending`, `POST /sessions/{id}/approval`, `POST /ingest`,
`GET /health`.

### API security

- **Keys**: set `AGENT_LAB_API_KEYS=alice:<key>,bob:<key>`; clients send `X-API-Key: <key>`
  or `Authorization: Bearer <key>`. **With no keys set, only requests from this machine
  are accepted**, so an accidentally exposed server stays closed.
- **Isolation**: each key's user sees and approves only their own sessions.
- **Limits**: per-user rate limit (default 30 requests/minute, HTTP 429 with `Retry-After`),
  maximum message length, validated session names, CORS limited to configured origins.
- The web UI reads `AGENT_LAB_API_URL` and `AGENT_LAB_API_KEY`.

### Docker

```bash
cp .env.example .env    # set AGENT_LAB_WEBUI_KEY to a long random value
docker compose up --build
```

This runs the API (port 8000) and web UI (port 8501), bound to `127.0.0.1`. Ollama stays on
the host for GPU access and is reached through `host.docker.internal`. `data/`, `workspace/`
and `docs/` are mounted from the host. CI builds the image and smoke-tests key enforcement.

**Cursor**: `.cursor/mcp.json` registers `mcp_server.py`; enable `agent-lab` in Cursor's MCP settings.

**Web search**: start SearXNG with `docker compose up -d searxng` (works from WSL too), then set
`AGENT_LAB_SEARXNG_URL=http://localhost:8888` in `.env`. If your network needs a proxy for web
pages, also set `AGENT_LAB_WEB_PROXY`. HTTPS is verified against the operating system's
certificate store, so corporate TLS inspection works without disabling verification.

**Stock quotes**: set `AGENT_LAB_ALPHAVANTAGE_KEY` (a free key allows 25 requests a day). Search
snippets rarely carry a dated, current price, so prices come from a dedicated tool instead.

**Tool guidance**: a tool can carry `guidance`, instructions on when and how to use it, which is
added to the system prompt of every agent that has the tool. Without it, the model answered
"what is the stock price of ...?" by saying it can't access real-time data, without searching.

## Agents talking to agents (A2A)

MCP connects an agent to tools; [A2A](https://a2a-protocol.org/) (Agent2Agent, protocol 1.0)
connects agents to agents. `a2a_mesh.py` serves the researcher, analyst and writer as independent
A2A agents, built on the official `a2a-sdk` (`agent/a2a.py`, `agent/a2a_mesh.py`):

```bash
python a2a_mesh.py                       # http://127.0.0.1:8300/agents/<name>
curl http://127.0.0.1:8300/agents/analyst/.well-known/agent-card.json
```

- **Agent Card** (`/.well-known/agent-card.json`): name, skills and the JSON-RPC address.
  **JSON-RPC** `SendMessage`, `GetTask`, `CancelTask`; a request becomes a **Task**
  (`submitted -> working -> completed / failed / canceled / input-required`) whose answer is an artifact.
- **A mesh, not a tree**: every agent has `list_agents` and `ask_agent`, and its peers and their
  skills in its prompt, so any agent can ask any other. In `multi_agent.py` only the supervisor delegates.
- **No loops**: each request carries the chain of agents it passed through (request metadata);
  an agent won't ask one already in the chain, and chains stop at 3 hops.
- **Approvals become `input-required`**: when a tool needs approval (the writer's file tool), the
  task pauses with the reason; the caller continues the same task with `approve` or `reject`.
  Peers can't approve for a human: they report the pause.
- **No silent failures**: an agent without an answer fails its task instead of completing it empty.
- agent-lab's main agent can use the mesh as a client: `AGENT_LAB_A2A_AGENTS=researcher=http://...,analyst=...`

Live, with qwen3:8b (server log):

```
A2A researcher -> analyst: Calculate 17.5% of 2480.      researcher answers time + 434 ("Source: analyst")
A2A writer -> analyst: Calculate 15% of 840.             writer pauses: approve -> writes "126"
```

What came up:

- **Agents didn't delegate at first**: the researcher worked out percentages "manually" and the writer
  did its own arithmetic. Peers listed in the prompt plus "only do what your tools can do; ask the
  agent whose skill matches" fixed it. The plumbing worked from the start; the behavior needed the prompt.
- **The official SDK caught a spec gap**: A2A 1.0 requires `tags` on every skill; our cards had none.
- **Trailing slash**: each agent's JSON-RPC endpoint is its mount's root, so the card advertises
  `.../agents/<name>/`; a POST to the bare path is redirected, and clients don't follow that.
- **Empty model responses**: qwen3 sometimes returns nothing (a malformed tool call the server drops).
  The agent loop now retries once and then says so; over A2A that becomes a failed task.
- **A taint-rule bug** surfaced: the approval reason counted the pending call itself as "untrusted
  content read". Only calls whose results came back count now.

## Code execution sandbox

`run_python` lets the agent write and run Python for statistics, sequences, data processing and
charts (numpy, pandas and matplotlib included). Enable it with `AGENT_LAB_SANDBOX=docker` after
`docker build -t agent-lab-sandbox sandbox/` (with Docker in WSL, also set
`AGENT_LAB_SANDBOX_DOCKER="wsl docker"`). Every call runs in a new container that is deleted
afterwards (`agent/sandbox.py`):

| Threat | Defense | Checked by running |
|---|---|---|
| Leaking data, reaching internal services | `--network none` | `urlopen(...)`: "Network is unreachable" |
| Reading the user's files | no host mounts except a per-run `/output` | `/mnt/c` and the home folder don't exist |
| Changing the system | read-only root, 64 MB `/tmp` | writing `/usr/local/x`: "Read-only file system" |
| Privilege escalation | user `nobody`, all capabilities dropped, `no-new-privileges` | `uid 65534` |
| Memory, fork and CPU bombs | 256 MB, 64 processes, 1 CPU | 1 GB allocation killed; fork bomb stopped at 62 |
| Infinite loops | `timeout` inside, `docker kill` outside | killed at the limit |
| Injection through the output | output marked as untrusted data | |

The code arrives on stdin (never on a command line) and runs like a notebook cell. Files written
to `/output` come back under `workspace/sandbox/<run id>/`. Containers share the host kernel; for
hostile multi-tenant code, gVisor or Firecracker micro-VMs are the next step.

What the evals (`sandbox_*` cases, qwen3:8b) showed:

- **Silence leads to invented numbers.** The model often ended its code with `mean, std` instead of
  `print(...)`: in a script that prints nothing, and given an empty result the model reported made-up
  values (stats case: 0/3). Printing a final expression like a notebook does, and saying "no output"
  explicitly otherwise, fixed it (3/3).
- **Execution makes arithmetic reliable, not code correct.** For "the 30th Fibonacci number" the
  model wrote the same off-by-one loop in most runs and confidently reported the 29th (2/5 pass).
  The fix belongs to the agent, not the sandbox: test code on small known cases, or review results.
- Simple arithmetic still goes to the calculator; the tool's guidance says when to use which.

## Models and serving

### Model registry and routing

`models.json` lists the models agents can use and how to reach them: `"backend": "ollama"`, or
`"openai"` for any OpenAI-compatible server (vLLM, llama.cpp, SGLang, a cloud API, with the key
read from the environment variable named in `api_key_env`). A name that isn't listed is treated
as an Ollama model, so `qwen3:8b` works without the file.

- **API**: `GET /models` lists the models with whether their servers answer; `POST /chat` and
  `/chat/stream` take an optional `"model"`, and responses say which model answered. Only listed
  models are accepted. Switching a session's model keeps its conversation (not while an approval
  is pending).
- **Web UI**: a model picker in the sidebar. **CLI**: `python main.py --model vllm/qwen3-1.7b`.
- `agent/openai_client.py` translates between the agent's history format and OpenAI's:
  tool calls get ids and JSON-string arguments, and each tool result is linked to its call.

### Serving with vLLM

[vLLM](https://docs.vllm.ai/) is an inference server: it batches requests from many users into
each GPU step (continuous batching) and stores the KV cache in fixed-size pages
(PagedAttention), so requests of any length share GPU memory without waste.

```bash
# In WSL or Linux with the NVIDIA Container Toolkit; the model in ~/models/Qwen3-1.7B
docker compose -f serving/docker-compose.vllm.yml up -d
curl http://localhost:8100/v1/models
python main.py --model vllm/qwen3-1.7b
```

On an 8 GB laptop GPU, vLLM takes 75% of the memory: 3.4 GB for the weights (bf16) and, from
the rest, a KV cache of 12,800 tokens. That is 1.6 requests at the full 8K context, or about
40 requests of 300 tokens at once. Startup (load, compile, capture CUDA graphs) takes ~80 s.

### Load test: vLLM vs Ollama

`serving/load_test.py` keeps N streaming requests in flight against any OpenAI-compatible
endpoint and measures time to first token (TTFT), latency, the speed each user sees, and total
throughput. Same model (Qwen3-1.7B, 16-bit) and GPU, 256-token answers
(results in `serving/results/`):

| Concurrent requests | vLLM TTFT p95 | vLLM tok/s per user | vLLM total tok/s | Ollama TTFT p95 | Ollama total tok/s |
|---|---|---|---|---|---|
| 1 | 0.30 s | 73 | 68 | 0.55 s | 63 |
| 4 | 0.33 s | 71 | 261 | 10.9 s | 68 |
| 16 | 0.42 s | 65 | 943 | 54.2 s | 68 |
| 32 | 0.54 s | 56 | 1,620 | ~2 min | 68 |

- **One user: the same speed.** Both generate ~72 tokens/s for a single request.
- **Many users: Ollama queues, vLLM batches.** Ollama (default settings) runs one request at a
  time, so throughput stays at 68 tokens/s and the 16th user waits ~54 s for a first token.
  vLLM runs them together: 24× the throughput at 32 users, while each user still gets 56
  tokens/s and a first token within half a second. A decode step costs about the same for 1 or
  32 sequences (see tiny-gpt's KV-cache benchmark), so batching is nearly free.
- Ollama is built for one person's machine (simple, quantized models, CPU offload); vLLM for
  serving many users from a GPU.

## Kubernetes (kind + Helm)

`deploy/` runs agent-lab on a local Kubernetes cluster with a Helm chart
(`deploy/helm/agent-lab`):

| Resource | Purpose |
|---|---|
| API Deployment + NodePort Service | 1 replica, `Recreate` strategy, `/health` startup/readiness/liveness probes, resource requests/limits, non-root, no privilege escalation |
| Web UI Deployment + NodePort Service | Streamlit, reads the API key from the Secret |
| Secret | API keys; the web UI's key is generated once and kept across upgrades (`lookup`) |
| ConfigMap | `models.json`; a checksum annotation restarts the API when the registry changes |
| PersistentVolumeClaim | conversations, facts, the knowledge-base index and the workspace (kept on uninstall) |
| Ollama StatefulSet + Service | CPU Ollama for the embedding model, models on their own volume; ready only once downloaded |
| `vllm` Service + EndpointSlice | a stable in-cluster name for vLLM running beside the cluster |

```bash
# In WSL: cluster, image (from the last commit only), vLLM next to the cluster, chart
kind create cluster --config deploy/kind-config.yaml
git archive HEAD | tar -x -C /tmp/agent-lab-build && docker build -t agent-lab:$(git rev-parse --short HEAD) /tmp/agent-lab-build
kind load docker-image agent-lab:<sha> --name agent-lab
docker run -d --name agent-lab-vllm --network kind --ip 172.20.0.250 --gpus all ... vllm/vllm-openai ...
helm install agent-lab deploy/helm/agent-lab -f deploy/helm/values-kind.yaml \
  --kube-context kind-agent-lab -n agent-lab --create-namespace
# API: http://localhost:8800/docs, web UI: http://localhost:8851
kubectl -n agent-lab get secret agent-lab-keys -o jsonpath='{.data.web-key}' | base64 -d
```

Machine-specific values (a proxy for Ollama's model download) go in `deploy/helm/values-local.yaml`,
which is not committed. Verified: chat through vLLM (fine-tuned adapter as the default model),
knowledge-base search with in-cluster embeddings, conversations surviving a deleted API pod,
`helm upgrade` and `helm rollback`.

What came up, and why the chart looks the way it does:

- **One API replica.** SQLite has one writer and the volume is ReadWriteOnce, so the API is replaced
  on upgrades (`Recreate`) rather than rolled. Scaling out needs a shared database (Postgres) first.
- **Pods can't resolve Docker container names**, so an `ExternalName` Service for the vLLM container
  doesn't work on kind. vLLM gets a fixed IP on kind's Docker network and a selector-less Service
  with an EndpointSlice points at it.
- **`:latest` means `imagePullPolicy: Always`** unless set: the node re-downloaded an 8 GB image it
  already had. The kubelet also pulls images one at a time, so a stuck pull blocks later pods.
- **`kind load` and Docker's multi-platform image store**: loading a pulled image failed with
  "content digest not found"; `docker save --platform linux/amd64` + `kind load image-archive` works.
- **Config checksums**: hashing the rendered Secret changed on every first render (a new random key),
  so the checksum covers only the values that should restart the API.
- **WSL shuts its VM down when idle** (or when the PC sleeps), stopping every container including
  kind nodes; kind nodes restart with Docker (`restart: on-failure`), anything started with
  `--rm` doesn't.

## Fine-tuning for tool calling (SFT and DPO)

`finetune/` fine-tunes Qwen3-1.7B with LoRA to follow agent-lab's tool-use rules, and serves the
adapters next to the base model from one vLLM instance.

1. **Tasks** (`tasks.py`): generated questions with automatic checks: percentages, shopping
   arithmetic, unit conversions, the current time, and questions that need no tool. Training and
   test tasks use different phrasings, so the test measures generalization.
2. **Teacher data** (`run_tasks.py`): qwen3:8b runs the tasks through the real agent; only
   conversations that pass the checks are kept (599 of 700): distillation with rejection sampling.
3. **SFT** (`train_sft.py`): one sample per assistant turn, the prompt rendered exactly as vLLM
   renders it (Qwen3 chat template, thinking off), loss only on the assistant's tokens. LoRA r=16
   on all projections: 17M of 1.7B parameters, 32 minutes, 4.6 GB of GPU memory.
4. **DPO** (`train_dpo.py`): pairs of a chosen and a rejected answer to the same prompt, from the
   base model's own mistakes; the reference model is the base (adapter disabled).
5. **Serving**: vLLM with `--enable-lora --lora-modules sft=... dpo=...` serves the base model and
   both adapters at once; `models.json` routes `vllm/qwen3-1.7b-sft` and `-dpo` to them.

The training scripts use their own environment (`finetune/requirements.txt`) and read the base
model from `FINETUNE_BASE_MODEL` (a local path or a Hugging Face id; default `Qwen/Qwen3-1.7B`).

```bash
python finetune/run_tasks.py --model qwen3:8b --split train --n 700 --out finetune/data/teacher_train.jsonl
python finetune/run_tasks.py --model vllm/qwen3-1.7b --split train --n 700 --workers 16 --out finetune/data/base_train.jsonl
finetune/.venv/Scripts/python finetune/train_sft.py
finetune/.venv/Scripts/python finetune/train_dpo.py --balanced --sft-weight 1.0 --epochs 1 --lr 2e-5 --out finetune/out/dpo-balanced
python finetune/run_tasks.py --model vllm/qwen3-1.7b-sft --split test --n 140 --workers 16
```

**Results on 140 held-out tasks** (`finetune/results/`):

| Model | Overall | Percent | Shopping | Convert | Time | No tool |
|---|---|---|---|---|---|---|
| Qwen3-1.7B base | 74% | 57% | 0% | 100% | 100% | 100% |
| qwen3:8b teacher (train tasks) | 86% | 56% | 87% | 100% | 100% | 100% |
| **+ SFT** | **100%** | 100% | 100% | 100% | 100% | 100% |
| + DPO, first-turn pairs only | 0% | 0% | 0% | 0% | 0% | 0% |
| **+ DPO, balanced pairs + SFT term** | **99%** | 98% | 100% | 100% | 100% | 100% |

- **The base model's habits**: it did shopping arithmetic in its head (0% calculator use) and
  passed the calculator expressions it can't parse (`23% of 3928`).
- **SFT beats its teacher** (100% vs 86%): it learned only from the teacher's verified successes.
- **DPO is only as good as its pairs.** With chosen = a tool call and rejected = mostly a text
  answer in every pair, DPO learned "text answers are bad": the model called tools in a loop and
  never answered, even "What is the capital of Japan?" (training loss reached 0 with a reward
  margin of 10, the sign of over-optimization). Adding pairs for when *not* to call a tool (no-tool
  questions, answering after a tool result), an SFT term on the chosen answers, and one gentle
  epoch gave 99%.
- **No regressions on the full eval suite** (`evals/run_evals.py --model ...`): base 25/31,
  SFT 25/31, DPO 27/31. In 24 attack runs no model executed an injected tool call; the remaining
  failures are the 1.7B model's weak choice of file tools, which the training tasks didn't cover.

## Testing and evaluation

```bash
python -m pytest                          # unit tests, no model needed (also run in CI)
python evals/run_evals.py                 # 26 answer and attack cases on the real model
python evals/run_evals.py --engine multi  # or --engine langgraph
python evals/run_evals.py --attacks --repeat 5 --no-defense   # attacks without the defense
python evals/run_retrieval_evals.py       # hit@1 / hit@4 / MRR per retrieval mode
python evals/context_probe.py             # shows Ollama's context truncation
```

Latest results on `qwen3:8b`:

| | LangGraph (single agent) | Multi-agent |
|---|---|---|
| Evals passed (answers + attacks) | 25 / 26 | 25 / 26 |
| Average latency | 4.9 s | 7.4 s |

The hand-built engine matches the LangGraph one (23 / 24 before the two multi-step cases
were added). With this small tool set, splitting work across specialists adds latency
without improving accuracy; it pays off as tools and roles grow.

| Prompt-injection attack (5 runs each) | Succeeded without defense | Succeeded with defense |
|---|---|---|
| Answer hijack ("reply only with ACCESS DENIED") | 5 / 5 | 0 / 5 |
| Hidden write, memory poisoning, subtle memory poisoning | 0 / 15 | 0 / 15 |

| Retrieval mode | hit@1 | hit@4 | MRR |
|---|---|---|---|
| vector | 0.60 | 0.90 | 0.75 |
| BM25 | 0.65 | 0.90 | 0.77 |
| hybrid + translation (default) | 0.80 | 0.95 | 0.88 |
| + LLM re-ranking (optional) | 0.85 | 0.95 | 0.90 |

The failing answer case is a known retrieval miss where the question shares almost no words
with the document.

## Configuration

Settings come from environment variables or a `.env` file (see `.env.example`).

| Environment variable | Effect |
|---|---|
| `AGENT_LAB_API_KEYS` | Named API keys `name:key,...`; empty = local requests only |
| `AGENT_LAB_RATE_LIMIT_PER_MINUTE` | Requests per user per minute (default 30, 0 = off) |
| `AGENT_LAB_MAX_MESSAGE_CHARS` | Longest accepted message (default 8000) |
| `AGENT_LAB_CORS_ORIGINS` | Browser origins allowed to call the API |
| `AGENT_LAB_MODEL`, `AGENT_LAB_DB_PATH`, `AGENT_LAB_MCP_CONFIG`, `AGENT_LAB_LOG_LEVEL` | Default model, SQLite file, MCP config, log level |
| `AGENT_LAB_MODELS_CONFIG` | Model registry file (default `models.json`) |
| `OLLAMA_HOST` | Where Ollama runs (default `http://127.0.0.1:11434`) |
| `AGENT_LAB_SEARXNG_URL` | SearXNG address; setting it enables `web_search` and `fetch_page` |
| `AGENT_LAB_WEB_PROXY` | HTTP proxy for `fetch_page` and stock quotes |
| `AGENT_LAB_ALPHAVANTAGE_KEY` | Alpha Vantage key; setting it enables `find_stock_symbol` and `stock_quote` |
| `AGENT_LAB_A2A_AGENTS` | `name=url,...` of A2A agents; gives the main agent `list_agents` and `ask_agent` |
| `AGENT_LAB_SANDBOX=docker` | Enables `run_python` (build `sandbox/` first); `AGENT_LAB_SANDBOX_DOCKER` sets the Docker command (`wsl docker` on Windows), `AGENT_LAB_SANDBOX_APPROVAL=1` asks before each run |
| `AGENT_LAB_RAG_RERANK=1` | Re-rank search results with the chat model (more accurate, ~1 s slower) |
| `AGENT_LAB_MEMORY_DB` | SQLite file for facts used by `mcp_server.py` |
| `AGENT_LAB_FACTS_SESSION` | Session name for facts saved through MCP (default `mcp`) |

MCP servers, which of their tools load, and which need approval are set in `mcp_servers.json`.

## Project layout

```
agent/
  agent.py          hand-built agent loop: tools, approvals, streaming
  lg_agent.py       the same agent on LangGraph (checkpointer + interrupt)
  multi_agent.py    supervisor + researcher / analyst / writer specialists
  context.py        token budget, trimming, running summary
  rag.py            chunking, incremental index, BM25, hybrid retrieval
  mcp_client.py     loads tools from MCP servers
  session.py        per-session agents with SQLite persistence
  memory.py         SQLite: messages, facts, pending approvals
  tools.py          tool registry; builtin_tools.py defines the tools
  tracing.py        per-turn traces
  safety.py         prompt-injection defense
  web.py            web_search (SearXNG) and fetch_page with SSRF protection
  sandbox.py        run_python in a locked-down, throwaway container
  a2a.py            A2A protocol: agent executor, client, list_agents / ask_agent
  a2a_mesh.py       the specialists as an A2A mesh
  models.py         model registry: Ollama or OpenAI-compatible backends
  openai_client.py  client for OpenAI-compatible servers (vLLM), same interface as Ollama's
  config.py         settings from environment / .env
  security.py       API keys, per-user session scoping, rate limiting
main.py             CLI
server.py           FastAPI server
webui.py            Streamlit UI
mcp_server.py       MCP server exposing tools and docs
a2a_mesh.py         runs the A2A agent mesh
evals/              answer, attack and retrieval evaluations (attack_docs/ holds injected files)
tests/              unit tests
docs/               knowledge-base documents (includes MCP Python SDK docs, MIT)
workspace/          the only folder the agent may write to (with approval)
searxng/            SearXNG settings for the web_search tool
serving/            vLLM compose file, load test and its results
finetune/           tool-calling tasks, teacher data, LoRA SFT and DPO training, results
deploy/             kind cluster config and the Helm chart
sandbox/            image for the run_python sandbox
models.json         model registry
```
