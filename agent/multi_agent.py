"""Multi-agent: a supervisor delegates to specialist agents on LangGraph.

    user -> supervisor --ask_researcher(task)--> researcher  (docs, files, time)
                       --ask_analyst(task)----> analyst     (calculator, units)
                       --ask_writer(task)-----> writer      (workspace files)
            <- answers come back as tool results; the supervisor may delegate
               again (e.g. research, then write) before answering the user.

The supervisor is a LangGraphAgent whose tools are handoffs (plus
remember_fact when memory is on). Each specialist is a LangGraphAgent compiled
without its own checkpointer and run as a subgraph inside the supervisor's
tools node, so:

  - it sees only its task, with its own prompt and a small tool set;
  - an approval request inside it pauses the whole graph, and resuming
    continues inside the specialist;
  - everything is saved by the supervisor's checkpointer.

The tools node handles one tool call per step. LangGraph re-runs a paused node
from its start when resuming, so finishing each delegation in its own step
keeps completed specialists from running twice.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Iterable

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_ollama import ChatOllama
from langgraph.config import get_stream_writer
from langgraph.graph import END

from .agent import REJECTED_RESULT, build_tool_registry
from .client import DEFAULT_NUM_CTX
from .lg_agent import AgentState, LangGraphAgent, _rounds_since_user
from .memory import MemoryStore
from .models import ModelSpec, make_chat_model
from .tools import ToolDef, ToolParam, ToolRegistry
from .tracing import Tracer

SUPERVISOR_PROMPT = (
    "You are a supervisor coordinating specialist agents. You have no information "
    "sources of your own: anything about the current time, current events or prices, "
    "documents, files, or any calculation must be delegated with the ask_* tools, never answered from memory. "
    "Specialists cannot see this conversation, so pass each one a complete, "
    "self-contained task in the 'task' argument, including any facts it needs. You may "
    "delegate several times, for example research first and then pass the findings to "
    "the writer. Only greetings and general knowledge may be answered without "
    "delegating. Never say a specialist did something unless its reply confirms it. "
    "When you have what you need, answer the user, naming the sources the specialists cited."
)

RESEARCHER_PROMPT = (
    "You are a research specialist. Use your tools to find the information the task "
    "asks for, then reply with a concise answer and name the source files."
)
ANALYST_PROMPT = (
    "You are an analysis specialist. Use your tools for every calculation and unit "
    "conversion, then reply with the result and how you got it."
)
WRITER_PROMPT = (
    "You are a writing specialist. Write the requested file with your tool, using the "
    "exact file name and content from the task, then confirm what you wrote."
)


@dataclass
class Specialist:
    name: str
    description: str
    prompt: str
    tools: list[str] = field(default_factory=list)
    # Its answers may repeat text from documents or files.
    untrusted_output: bool = False


DEFAULT_SPECIALISTS = [
    Specialist(
        "researcher",
        "Finds information in the knowledge base, the project's files and (when enabled) "
        "the web and stock quotes, and can check the current time. Give it a clear question.",
        RESEARCHER_PROMPT,
        ["search_knowledge_base", "web_search", "fetch_page", "find_stock_symbol",
         "stock_quote", "filesystem_read_text_file", "filesystem_list_directory",
         "get_current_time"],
        untrusted_output=True,
    ),
    Specialist(
        "analyst",
        "Does calculations and unit conversions. Give it the numbers and what to compute.",
        ANALYST_PROMPT,
        ["calculate", "unit_convert", "get_current_time"],
    ),
    Specialist(
        "writer",
        "Writes a file to the workspace folder. Give it the file name and the full content.",
        WRITER_PROMPT,
        ["workspace_write_file"],
    ),
]


class MultiAgent(LangGraphAgent):
    def __init__(
        self,
        model: str = "qwen3:8b",
        system_prompt: str = SUPERVISOR_PROMPT,
        tool_registry: ToolRegistry | None = None,
        max_tool_rounds: int = 10,
        think: bool = False,
        num_ctx: int = DEFAULT_NUM_CTX,
        context_budget: int | None = None,
        memory: MemoryStore | None = None,
        extra_tools: Iterable[ToolDef] = (),
        tracer: Tracer | None = None,
        session_id: str = "default",
        checkpointer: Any = None,
        llm: Any = None,
        injection_defense: bool = True,
        specialists: list[Specialist] | None = None,
        specialist_llms: dict[str, Any] | None = None,
        model_spec: ModelSpec | None = None,
    ):
        """specialist_llms: optional {name: chat model with tools bound}, for tests.
        model_spec: a registered model (agent/models.py) to use instead of Ollama."""
        pool = build_tool_registry(tool_registry, extra_tools, None, session_id)
        self.agents: dict[str, LangGraphAgent] = {}
        handoffs = ToolRegistry()
        # One chat model, bound to a different tool set per agent: each model
        # instance would otherwise create its own HTTP clients.
        base_llm: ChatOllama | None = None

        def bound(tools: ToolRegistry) -> Any:
            nonlocal base_llm
            if base_llm is None:
                base_llm = (make_chat_model(model_spec, think) if model_spec
                            else ChatOllama(model=model, reasoning=think, num_ctx=num_ctx))
            return base_llm.bind_tools(tools.list_schemas())

        for spec in specialists or DEFAULT_SPECIALISTS:
            tools = ToolRegistry()
            for name in spec.tools:
                if pool.get(name):
                    tools.register(pool.get(name))
            if not tools.list_schemas():
                continue  # e.g. no writer when the workspace MCP server is off
            self.agents[spec.name] = LangGraphAgent(
                model=model,
                system_prompt=spec.prompt,
                tool_registry=tools,
                max_tool_rounds=max_tool_rounds,
                think=think,
                num_ctx=num_ctx,
                checkpointer=False,
                llm=(specialist_llms or {}).get(spec.name) or bound(tools),
                injection_defense=injection_defense,
                session_id=f"{session_id}:{spec.name}",
            )
            handoffs.register(ToolDef(
                name=f"ask_{spec.name}",
                description=spec.description,
                params=[ToolParam(
                    name="task",
                    description="A complete, self-contained task for the specialist",
                )],
                untrusted_output=spec.untrusted_output,
            ))

        if llm is None:
            llm = bound(build_tool_registry(handoffs, (), memory, session_id))
        super().__init__(
            model=model,
            system_prompt=system_prompt,
            tool_registry=handoffs,
            max_tool_rounds=max_tool_rounds,
            think=think,
            num_ctx=num_ctx,
            context_budget=context_budget,
            memory=memory,
            tracer=tracer,
            session_id=session_id,
            checkpointer=checkpointer,
            llm=llm,
            injection_defense=injection_defense,
            model_spec=model_spec,
        )

    # ---- graph overrides ----------------------------------------------------

    def _build_graph(self):
        graph = super()._build_graph()
        # The tools node loops on itself until every tool call is answered.
        graph.branches["tools"].clear()
        graph.add_conditional_edges("tools", self._after_tools, ["tools", "model", END])
        return graph

    @staticmethod
    def _unanswered_calls(messages: list) -> list[dict]:
        for i in range(len(messages) - 1, -1, -1):
            if isinstance(messages[i], AIMessage):
                answered = {m.tool_call_id for m in messages[i + 1:] if isinstance(m, ToolMessage)}
                return [c for c in messages[i].tool_calls if c["id"] not in answered]
        return []

    def _tools_node(self, state: AgentState) -> dict:
        call = self._unanswered_calls(state["messages"])[0]
        name, args = call["name"], call["args"]
        if state["decisions"].get(call["id"]) == "rejected":
            return {"messages": [ToolMessage(REJECTED_RESULT, tool_call_id=call["id"])]}

        started = time.perf_counter()
        specialist = name.removeprefix("ask_")
        if name.startswith("ask_") and specialist in self.agents:
            task = self._task_from_args(args)
            if task:
                result = self._delegate(specialist, task)
            else:
                result = json.dumps({"error": f"{name} needs a 'task' describing the work."})
        else:
            get_stream_writer()({"type": "tool", "name": name, "args": args})
            result = self.tools.call(name, args)
        if self._trace:
            self._trace.record_tool(name, args, result, time.perf_counter() - started)
        return {"messages": [ToolMessage(self._mark_untrusted(name, result), tool_call_id=call["id"])]}

    def _after_tools(self, state: AgentState) -> str:
        if self._unanswered_calls(state["messages"]):
            return "tools"
        return END if _rounds_since_user(state["messages"]) >= self.max_tool_rounds else "model"

    @staticmethod
    def _task_from_args(args: dict) -> str:
        """The handoff's task. Small models sometimes pass the details as other
        arguments (e.g. file_name and content) instead; keep them as the task."""
        task = str(args.get("task") or "").strip()
        if task:
            return task
        return "\n".join(f"{key}: {value}" for key, value in args.items() if value)

    def _delegate(self, specialist: str, task: str) -> str:
        """Run a specialist on a task as a subgraph and return its answer.

        An approval request inside the specialist propagates out of this call
        and pauses the whole graph; on resume this node runs again and the
        specialist continues where it stopped.
        """
        get_stream_writer()({"type": "agent", "name": specialist, "task": task})
        agent = self.agents[specialist]
        agent._trace = self._trace
        try:
            result = agent.graph.invoke({"messages": [HumanMessage(task)], "decisions": {}})
        finally:
            agent._trace = None
        last = result["messages"][-1]
        return last.content if isinstance(last, AIMessage) else ""

    def describe(self) -> str:
        """Supervisor graph plus the specialists and their tools."""
        lines = [self.mermaid(), "", "Specialists:"]
        for name, agent in self.agents.items():
            tools = ", ".join(s["function"]["name"] for s in agent.tools.list_schemas())
            lines.append(f"  {name}: {tools}")
        return "\n".join(lines)
