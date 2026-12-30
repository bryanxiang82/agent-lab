"""A2A (Agent2Agent protocol 1.0): agents that talk to each other.

MCP connects an agent to tools; A2A connects agents to agents. Each agent here is
an independent A2A server, built on the official a2a-sdk:

    GET  <agent url>/.well-known/agent-card.json   who it is, its skills, where to call it
    POST <agent url>/                               JSON-RPC: SendMessage, GetTask, CancelTask, ...

A request becomes a Task (submitted -> working -> completed / failed / canceled)
whose answer comes back as an artifact.

On top of the protocol, every agent gets two tools, so any agent can ask any
other directly (a mesh, not a supervisor tree):

    list_agents()         the other agents and their skills, from their Agent Cards
    ask_agent(name, task) send a task over A2A and return the answer

Loops: each request carries the chain of agents it has passed through (request
metadata "agent_lab_chain"). An agent won't ask one already in the chain, and
chains stop at MAX_HOPS, so A -> B -> A or endless forwarding can't happen.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import threading
import uuid
from dataclasses import dataclass, field
from typing import Callable

import httpx
from a2a.client import ClientConfig, create_client
from a2a.helpers.proto_helpers import get_artifact_text, get_message_text, new_task_from_user_message
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandlerV2
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types.a2a_pb2 import (
    AgentCapabilities, AgentCard, AgentInterface, AgentSkill, Message, Part, Role, SendMessageRequest,
    TaskState,
)

from .agent import EMPTY_REPLY
from .tools import ToolDef, ToolParam

logger = logging.getLogger("agent.a2a")

CHAIN_KEY = "agent_lab_chain"
MAX_HOPS = 3
TIMEOUT = 300.0

# The chain of the request an agent is working on, read by its ask_agent tool.
_current_chain: contextvars.ContextVar[list[str]] = contextvars.ContextVar("a2a_chain", default=[])


@dataclass
class AgentSpec:
    """One agent of the mesh."""
    name: str
    description: str
    skills: list[dict] = field(default_factory=list)  # {"id", "name", "description", "examples"}


def agent_card(spec: AgentSpec, url: str) -> AgentCard:
    return AgentCard(
        name=spec.name,
        description=spec.description,
        version="1.0.0",
        supported_interfaces=[AgentInterface(url=url, protocol_binding="JSONRPC", protocol_version="1.0")],
        capabilities=AgentCapabilities(streaming=False),
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        skills=[AgentSkill(id=s["id"], name=s["name"], description=s["description"],
                           tags=s.get("tags", []), examples=s.get("examples", [])) for s in spec.skills],
    )


# ---- server side -------------------------------------------------------------------

class LabAgentExecutor(AgentExecutor):
    """Runs an agent-lab Agent for each A2A task. One Agent per A2A context, so
    follow-up messages in the same context continue the conversation."""

    def __init__(self, name: str, make_agent: Callable[[], object]):
        self.name = name
        self.make_agent = make_agent
        self._agents: dict[str, object] = {}
        self._lock = threading.Lock()

    def _agent_for(self, context_id: str):
        with self._lock:
            if context_id not in self._agents:
                self._agents[context_id] = self.make_agent()
            return self._agents[context_id]

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        task = context.current_task
        if task is None:
            task = new_task_from_user_message(context.message)
            await event_queue.enqueue_event(task)
        updater = TaskUpdater(event_queue, task.id, task.context_id)
        await updater.start_work()

        chain = [str(n) for n in context.metadata.get(CHAIN_KEY, [])] + [self.name]
        agent = self._agent_for(task.context_id)
        text = context.get_user_input()
        token = _current_chain.set(chain)
        try:
            # The Agent is synchronous; to_thread copies the context, chain included.
            if agent.pending and task.status.state == TaskState.TASK_STATE_INPUT_REQUIRED:
                approved = text.strip().lower() in ("approve", "approved", "yes", "y")
                reply = await asyncio.to_thread(agent.resolve, agent.pending["id"], approved)
            else:
                reply = await asyncio.to_thread(agent.chat, text)
        except Exception as exc:  # noqa: BLE001 — report as a failed task, not a crashed server
            await updater.failed(updater.new_agent_message([Part(text=f"{type(exc).__name__}: {exc}")]))
            return
        finally:
            _current_chain.reset(token)

        if agent.pending:
            # A tool needs approval: A2A's input-required state. The caller continues
            # the same task with "approve" or "reject".
            p = agent.pending
            await updater.requires_input(updater.new_agent_message([Part(text=(
                f"Approval needed to run {p['name']}({json.dumps(p['args'], ensure_ascii=False)})."
                + (f" {p['reason']}" if p.get("reason") else "")
                + " Reply 'approve' or 'reject' in this task."))]))
            return
        if not reply.strip() or reply == EMPTY_REPLY:
            # A caller must be able to tell "no answer" from an answer.
            await updater.failed(updater.new_agent_message([Part(text=f"{self.name} produced no answer.")]))
            return
        await updater.add_artifact([Part(text=reply)], name="answer")
        await updater.complete()

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        task = context.current_task
        if task is not None:
            await TaskUpdater(event_queue, task.id, task.context_id).cancel()


def a2a_routes(spec: AgentSpec, url: str, make_agent: Callable[[], object]) -> list:
    """Starlette routes serving one agent: its Agent Card and its JSON-RPC endpoint."""
    card = agent_card(spec, url)
    handler = DefaultRequestHandlerV2(
        agent_executor=LabAgentExecutor(spec.name, make_agent),
        task_store=InMemoryTaskStore(),
        agent_card=card,
    )
    return create_agent_card_routes(card) + create_jsonrpc_routes(handler, rpc_url="/")


# ---- client side -------------------------------------------------------------------

async def _send(url: str, text: str, chain: list[str], http: httpx.AsyncClient | None) -> str:
    own_http = http is None
    http = http or httpx.AsyncClient(timeout=TIMEOUT, trust_env=False)
    try:
        client = await create_client(url, client_config=ClientConfig(streaming=False, httpx_client=http))
        request = SendMessageRequest(
            message=Message(message_id=uuid.uuid4().hex, role=Role.ROLE_USER, parts=[Part(text=text)]),
            metadata={CHAIN_KEY: chain},
        )
        answer, state = "", ""
        async for event in client.send_message(request):
            if event.HasField("task"):
                state = TaskState.Name(event.task.status.state)
                answer = "\n".join(get_artifact_text(a) for a in event.task.artifacts) or \
                    (get_message_text(event.task.status.message) if event.task.status.HasField("message") else "")
            elif event.HasField("message"):
                answer = get_message_text(event.message)
        if state == "TASK_STATE_INPUT_REQUIRED":
            # Peers can't approve on a human's behalf: report it instead.
            return f"(paused, waiting for human approval) {answer}"
        return answer if answer else f"(no answer; task state {state})"
    finally:
        if own_http:
            await http.aclose()


def send_task(url: str, text: str, chain: list[str] | None = None,
              http_factory: Callable[[], httpx.AsyncClient] | None = None) -> str:
    """Send a task to an A2A agent and wait for its answer (synchronous)."""
    async def run():
        http = http_factory() if http_factory else None
        try:
            return await _send(url, text, chain or [], http)
        finally:
            if http is not None:
                await http.aclose()
    return asyncio.run(run())


async def fetch_card(url: str, http: httpx.AsyncClient) -> dict:
    response = await http.get(url.rstrip("/") + "/.well-known/agent-card.json")
    response.raise_for_status()
    return response.json()


def peer_tools(self_name: str | None, directory: dict[str, str],
               http_factory: Callable[[], httpx.AsyncClient] | None = None) -> list[ToolDef]:
    """list_agents and ask_agent for one agent (self_name None: an outside caller).

    directory: agent name -> A2A URL.
    """
    def make_http() -> httpx.AsyncClient:
        return http_factory() if http_factory else httpx.AsyncClient(timeout=TIMEOUT, trust_env=False)

    def list_agents() -> str:
        async def run():
            async with make_http() as http:
                lines = []
                for name, url in directory.items():
                    if name == self_name:
                        continue
                    try:
                        card = await fetch_card(url, http)
                    except httpx.HTTPError:
                        lines.append(f"- {name}: (not reachable)")
                        continue
                    skills = "; ".join(s.get("description", "") for s in card.get("skills", []))
                    lines.append(f"- {name}: {card.get('description', '')}" + (f" Skills: {skills}" if skills else ""))
                return "\n".join(lines) or "No other agents."
        return asyncio.run(run())

    def ask_agent(agent: str, task: str) -> str:
        chain = _current_chain.get() or ([self_name] if self_name else [])
        if agent not in directory or agent == self_name:
            others = ", ".join(n for n in directory if n != self_name)
            return json.dumps({"error": f"Unknown agent {agent!r}. Available: {others}."})
        if agent in chain:
            return json.dumps({"error": f"{agent} is already working on this request "
                                        f"(chain: {' -> '.join(chain)}); answer with what you have."})
        if len(chain) >= MAX_HOPS:
            return json.dumps({"error": f"Delegation limit reached ({' -> '.join(chain)}); "
                                        "answer with what you have."})
        logger.info("A2A %s -> %s: %s", " -> ".join(chain) or "client", agent, task[:200])
        try:
            answer = send_task(directory[agent], task, chain, http_factory)
        except Exception as exc:  # noqa: BLE001 — the asking agent should see why
            return json.dumps({"error": f"Could not reach {agent}: {type(exc).__name__}: {exc}"})
        logger.info("A2A %s <- %s: %s", " -> ".join(chain) or "client", agent, answer[:200])
        return f"[{agent}] {answer}"

    return [
        ToolDef(
            name="list_agents",
            description="List the other agents you can ask for help, with their skills.",
            func=list_agents,
        ),
        ToolDef(
            name="ask_agent",
            description=(
                "Ask another agent to do a task (over the A2A protocol) and get its answer. "
                "The other agent cannot see this conversation: give a complete, self-contained task."
            ),
            params=[ToolParam(name="agent", description="The agent's name, from list_agents"),
                    ToolParam(name="task", description="A complete, self-contained task")],
            func=ask_agent,
            # Another agent's answer may repeat text from documents or web pages.
            untrusted_output=True,
        ),
    ]
