"""The same agent, built on LangGraph instead of a hand-written loop.

Graph:   START -> model -> (tool calls?) -> approve -> tools -> model ... -> END

  model    calls the chat model with the compacted context (same ContextBuilder
           as the hand-built Agent)
  approve  asks for approval of guarded tools with interrupt(). LangGraph
           re-runs a node from its start when resuming, so this node must have
           no side effects; tools only run in the next node.
  tools    runs approved tools and records rejected ones

State lives in a LangGraph checkpointer (SQLite by default), keyed by
thread_id = session_id, so history and paused approvals survive a restart
without any persistence code of our own.

LangGraphAgent exposes the same methods as Agent (chat, chat_stream, resolve,
resolve_stream, pending, reset, facts, last_trace), so the two can be compared
on the same evaluation cases.
"""

from __future__ import annotations

import os
import sqlite3
import time
from typing import Annotated, Any, Iterable, Iterator, TypedDict

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_ollama import ChatOllama
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt

from .agent import (
    CANCELLED_RESULT,
    DEFAULT_SYSTEM_PROMPT,
    REJECTED_RESULT,
    REPLY_RESERVE_TOKENS,
    SUMMARY_PROMPT,
    ApprovalError,
    build_tool_registry,
    compose_system_prompt,
)
from .chat_history import ChatHistory
from .client import DEFAULT_NUM_CTX
from .context import ContextBuilder, estimate_tokens
from .memory import MemoryStore
from .models import ModelSpec, make_chat_model, make_client
from .safety import approval_reason, wrap_untrusted
from .tools import ToolDef, ToolRegistry
from .tracing import Tracer, TurnTrace

DEFAULT_CHECKPOINT_DB = os.path.join("data", "langgraph.db")


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    # tool_call_id -> "approved" / "rejected", for the latest assistant message
    decisions: dict[str, str]


# ---- message conversion ----------------------------------------------------

def to_dicts(messages: Iterable[BaseMessage]) -> list[dict]:
    """LangChain messages -> the plain dicts ContextBuilder works with."""
    out: list[dict] = []
    for m in messages:
        if isinstance(m, HumanMessage):
            out.append({"role": "user", "content": m.content})
        elif isinstance(m, AIMessage):
            d: dict[str, Any] = {"role": "assistant", "content": m.content or ""}
            if m.tool_calls:
                d["tool_calls"] = [
                    {"id": tc["id"], "function": {"name": tc["name"], "arguments": tc["args"]}}
                    for tc in m.tool_calls
                ]
            out.append(d)
        elif isinstance(m, ToolMessage):
            out.append({"role": "tool", "content": m.content, "tool_call_id": m.tool_call_id})
    return out


def to_messages(dicts: Iterable[dict]) -> list[BaseMessage]:
    """Plain dicts -> LangChain messages (keeping tool_call ids)."""
    out: list[BaseMessage] = []
    for d in dicts:
        role = d["role"]
        if role == "system":
            out.append(SystemMessage(d["content"]))
        elif role == "user":
            out.append(HumanMessage(d["content"]))
        elif role == "assistant":
            calls = [
                {"id": tc["id"], "name": tc["function"]["name"], "args": tc["function"]["arguments"]}
                for tc in d.get("tool_calls") or []
            ]
            out.append(AIMessage(d["content"], tool_calls=calls))
        elif role == "tool":
            out.append(ToolMessage(d["content"], tool_call_id=d["tool_call_id"]))
    return out


def _rounds_since_user(messages: list[BaseMessage]) -> int:
    rounds = 0
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            break
        if isinstance(m, AIMessage):
            rounds += 1
    return rounds


# ---- the agent -------------------------------------------------------------

class LangGraphAgent:
    def __init__(
        self,
        model: str = "qwen3:8b",
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        tool_registry: ToolRegistry | None = None,
        max_tool_rounds: int = 10,
        think: bool = False,
        num_ctx: int = DEFAULT_NUM_CTX,
        context_budget: int | None = None,
        memory: MemoryStore | None = None,
        extra_tools: Iterable[ToolDef] = (),
        tracer: Tracer | None = None,
        session_id: str = "default",
        checkpointer: BaseCheckpointSaver | bool | None = None,
        llm: Any = None,
        injection_defense: bool = True,
        model_spec: ModelSpec | None = None,
    ):
        """llm: optional chat model that already has the tools bound (for tests).
        model_spec: a registered model (agent/models.py) to use instead of Ollama.

        checkpointer: None uses SQLite in data/; False compiles without one,
        for use as a subgraph that inherits its parent's checkpointer.
        """
        self.session_id = session_id
        self.injection_defense = injection_defense
        self.memory = memory
        self.tracer = tracer
        self.max_tool_rounds = max_tool_rounds
        self.last_trace: TurnTrace | None = None
        self._trace: TurnTrace | None = None

        self.tools = build_tool_registry(tool_registry, extra_tools, memory, session_id)
        self.system_prompt = compose_system_prompt(system_prompt, memory, injection_defense, self.tools)
        schemas = self.tools.list_schemas()
        if llm is None:
            chat_model = (make_chat_model(model_spec, think) if model_spec
                          else ChatOllama(model=model, reasoning=think, num_ctx=num_ctx))
            llm = chat_model.bind_tools(schemas)
        self.llm = llm

        # Created on first use: each Ollama client loads the system certificate
        # store (~0.25 s), and most conversations never need a summary.
        self._summary_client: Any = None
        self._summary_spec = model_spec or ModelSpec(name=model, num_ctx=num_ctx)
        if context_budget is None:
            context_budget = num_ctx - REPLY_RESERVE_TOKENS - estimate_tokens(str(schemas))
        self.context = ContextBuilder(budget=context_budget, summarize=self._summarize)

        if checkpointer is None:
            os.makedirs(os.path.dirname(DEFAULT_CHECKPOINT_DB), exist_ok=True)
            checkpointer = SqliteSaver(sqlite3.connect(DEFAULT_CHECKPOINT_DB, check_same_thread=False))
        self.checkpointer = checkpointer or None
        self.graph = self._build_graph().compile(checkpointer=self.checkpointer)

    # ---- graph ------------------------------------------------------------

    def _build_graph(self) -> StateGraph:
        graph = StateGraph(AgentState)
        graph.add_node("model", self._model_node)
        graph.add_node("approve", self._approve_node)
        graph.add_node("tools", self._tools_node)
        graph.add_edge(START, "model")
        graph.add_conditional_edges("model", self._after_model, ["approve", END])
        graph.add_edge("approve", "tools")
        graph.add_conditional_edges("tools", self._after_tools, ["model", END])
        return graph

    def _model_node(self, state: AgentState) -> dict:
        context = self.context.build(self.system_prompt, to_dicts(state["messages"]), self.facts())
        if self._trace:
            self._trace.record_context(self.context.stats)
        started = time.perf_counter()
        reply = self.llm.invoke(to_messages(context))
        if self._trace:
            usage = getattr(reply, "usage_metadata", None) or {}
            self._trace.record_llm(
                time.perf_counter() - started,
                prompt_tokens=usage.get("input_tokens"),
                completion_tokens=usage.get("output_tokens"),
                estimated_tokens=self.context.stats.get("estimated_tokens"),
                messages_sent=len(context),
            )
        return {"messages": [reply], "decisions": {}}

    def _after_model(self, state: AgentState) -> str:
        last = state["messages"][-1]
        return "approve" if isinstance(last, AIMessage) and last.tool_calls else END

    def _approve_node(self, state: AgentState) -> dict:
        history = to_dicts(state["messages"])
        decisions: dict[str, str] = {}
        for call in state["messages"][-1].tool_calls:
            reason = approval_reason(
                self.tools.get(call["name"]), history, self.tools, self.injection_defense
            )
            if reason:
                approved = interrupt({"name": call["name"], "args": call["args"], "reason": reason})
                decisions[call["id"]] = "approved" if approved else "rejected"
        return {"decisions": decisions}

    def _tools_node(self, state: AgentState) -> dict:
        write = get_stream_writer()
        results = []
        for call in state["messages"][-1].tool_calls:
            if state["decisions"].get(call["id"]) == "rejected":
                results.append(ToolMessage(REJECTED_RESULT, tool_call_id=call["id"]))
                continue
            write({"type": "tool", "name": call["name"], "args": call["args"]})
            started = time.perf_counter()
            result = self.tools.call(call["name"], call["args"])
            if self._trace:
                self._trace.record_tool(call["name"], call["args"], result, time.perf_counter() - started)
            results.append(ToolMessage(self._mark_untrusted(call["name"], result), tool_call_id=call["id"]))
        return {"messages": results}

    def _mark_untrusted(self, name: str, result: str) -> str:
        tool_def = self.tools.get(name)
        if not (self.injection_defense and tool_def and tool_def.untrusted_output):
            return result
        wrapped, flags = wrap_untrusted(name, result)
        if flags and self._trace:
            self._trace.record_injection(name, flags)
        return wrapped

    def _after_tools(self, state: AgentState) -> str:
        return END if _rounds_since_user(state["messages"]) >= self.max_tool_rounds else "model"

    # ---- public API (same as Agent) ----------------------------------------

    def chat(self, user_input: str, verbose: bool = False) -> str:
        return self._collect(self.chat_stream(user_input), verbose)

    def chat_stream(self, user_input: str) -> Iterator[dict]:
        return self._run(user_input, self._new_message_input(user_input))

    def resolve(self, approval_id: str, approved: bool, verbose: bool = False) -> str:
        return self._collect(self.resolve_stream(approval_id, approved), verbose)

    def resolve_stream(self, approval_id: str, approved: bool) -> Iterator[dict]:
        pending = self.pending
        if pending is None:
            raise ApprovalError("No tool call is waiting for approval.")
        if approval_id != pending["id"]:
            raise ApprovalError(f"Approval {approval_id!r} is not the pending one.")
        decision = "approved" if approved else "rejected"
        return self._run(
            f"[{decision} {pending['name']}]",
            Command(resume=approved),
            approval=(pending, decision),
        )

    @property
    def pending(self) -> dict[str, Any] | None:
        state = self.graph.get_state(self._config())
        if not state.interrupts:
            return None
        intr = state.interrupts[0]
        return {
            "id": intr.id,
            "name": intr.value["name"],
            "args": intr.value["args"],
            "reason": intr.value.get("reason", ""),
        }

    @property
    def history(self) -> ChatHistory:
        messages = self.graph.get_state(self._config()).values.get("messages", [])
        system = [{"role": "system", "content": self.system_prompt}] if self.system_prompt else []
        return ChatHistory(messages=system + to_dicts(messages))

    def reset(self) -> None:
        """Clear the conversation (saved facts stay)."""
        self.checkpointer.delete_thread(self.session_id)
        self.context.reset()

    def facts(self) -> list[str]:
        return self.memory.list_facts(self.session_id) if self.memory else []

    def mermaid(self) -> str:
        """The graph as a Mermaid diagram."""
        return self.graph.get_graph().draw_mermaid()

    # ---- internals --------------------------------------------------------

    def _config(self) -> dict:
        return {
            "configurable": {"thread_id": self.session_id},
            "recursion_limit": 4 * self.max_tool_rounds + 5,
        }

    def _new_message_input(self, user_input: str) -> dict:
        """A new message abandons a paused approval: answer its tool calls as
        cancelled (as if the tools node ran) before adding the message."""
        state = self.graph.get_state(self._config())
        messages = state.values.get("messages", [])
        if state.interrupts and messages and isinstance(messages[-1], AIMessage):
            cancelled = [
                ToolMessage(CANCELLED_RESULT, tool_call_id=call["id"])
                for call in messages[-1].tool_calls
            ]
            self.graph.update_state(self._config(), {"messages": cancelled}, as_node="tools")
        return {"messages": [HumanMessage(user_input)]}

    def _run(
        self,
        label: str,
        graph_input: Any,
        approval: tuple[dict, str] | None = None,
    ) -> Iterator[dict]:
        trace = self.tracer.start_turn(self.session_id, label) if self.tracer else None
        self._trace = trace
        if trace and approval:
            trace.record_approval(approval[0]["name"], approval[0]["args"], approval[1])
        reply = ""
        try:
            # subgraphs=True also surfaces events from subgraphs (e.g. specialist
            # agents); only top-level model tokens are the user-facing answer.
            for namespace, mode, data in self.graph.stream(
                graph_input, self._config(), stream_mode=["messages", "custom"], subgraphs=True
            ):
                if mode == "messages":
                    chunk, meta = data
                    text = chunk.content if isinstance(chunk.content, str) else ""
                    if not namespace and meta.get("langgraph_node") == "model" and text:
                        yield {"type": "token", "text": text}
                elif mode == "custom":
                    yield data

            pending = self.pending
            if pending:
                if trace:
                    trace.record_approval(pending["name"], pending["args"], "requested")
                yield {"type": "approval_required", **pending}
                return
            messages = self.graph.get_state(self._config()).values["messages"]
            reply = messages[-1].content if isinstance(messages[-1], AIMessage) else ""
            yield {"type": "done", "reply": reply}
        finally:
            self._trace = None
            if trace and self.tracer:
                self.last_trace = self.tracer.finish(trace, reply)

    @staticmethod
    def _collect(events: Iterator[dict], verbose: bool = False) -> str:
        reply = ""
        for event in events:
            if verbose and event["type"] == "agent":
                print(f"  [delegate -> {event['name']}] {event['task']}")
            if verbose and event["type"] == "tool":
                print(f"  [tool call] {event['name']}({event['args']})")
            if verbose and event["type"] == "approval_required":
                print(f"  [approval needed] {event['name']}({event['args']})")
            if event["type"] == "done":
                reply = event["reply"]
        return reply

    def _summarize(self, previous: str, transcript: str) -> str:
        if self._summary_client is None:
            self._summary_client = make_client(self._summary_spec)
        response = self._summary_client.chat(messages=[
            {"role": "system", "content": SUMMARY_PROMPT},
            {"role": "user", "content": (
                f"Current summary:\n{previous or '(none)'}\n\nNew messages:\n{transcript}"
            )},
        ])
        return (response.get("message", response).get("content") or "")
