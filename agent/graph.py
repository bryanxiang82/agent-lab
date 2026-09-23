"""LangGraph Planner + Executor multi-agent graph."""

from __future__ import annotations

import json
import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, StateGraph

from .langchain_tools import ALL_TOOLS

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    messages: Annotated[list, operator.add]
    plan: list[str]
    step_index: int
    step_results: list[str]
    final_answer: str


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

PLANNER_SYSTEM = (
    "You are a planning agent. Given a user question, break it down into a short "
    "numbered list of concrete steps. Each step should be a single actionable task "
    "that can be completed with available tools (get_current_time, calculate, "
    "unit_convert, search_knowledge_base) or with your own knowledge.\n\n"
    "Reply with ONLY the numbered list, one step per line. Example:\n"
    "1. Search the knowledge base for information about X\n"
    "2. Calculate Y\n"
    "3. Summarize the findings\n\n"
    "If the question is simple enough to answer in one step, just output one step.\n"
    "Do NOT include any other text besides the numbered steps."
)

EXECUTOR_SYSTEM = (
    "You are an execution agent. You are given a specific task step to complete. "
    "Use the available tools if needed, or answer from your own knowledge. "
    "Be concise and factual. Return only the result for this step."
)

SYNTHESIZER_SYSTEM = (
    "You are a synthesis agent. Given the user's original question and the results "
    "from each execution step, compose a clear and helpful final answer. "
    "Be concise but thorough."
)


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def plan_step(state: AgentState) -> dict[str, Any]:
    """Call the LLM to decompose the user question into a list of steps."""
    llm = ChatOllama(model="qwen3:8b")

    user_msg = None
    for m in reversed(state["messages"]):
        if isinstance(m, HumanMessage):
            user_msg = m
            break

    response = llm.invoke([
        SystemMessage(content=PLANNER_SYSTEM),
        user_msg or HumanMessage(content="Hello"),
    ])

    lines = response.content.strip().splitlines()
    steps: list[str] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        cleaned = line.lstrip("0123456789.)- ").strip()
        if cleaned:
            steps.append(cleaned)

    if not steps:
        steps = ["Answer the user's question directly"]

    return {
        "plan": steps,
        "step_index": 0,
        "step_results": [],
        "messages": [AIMessage(content=f"[Planner] Steps:\n" + "\n".join(
            f"  {i+1}. {s}" for i, s in enumerate(steps)
        ))],
    }


def execute_step(state: AgentState) -> dict[str, Any]:
    """Execute the current step using the LLM with tool access."""
    llm = ChatOllama(model="qwen3:8b")
    llm_with_tools = llm.bind_tools(ALL_TOOLS)
    tool_map = {t.name: t for t in ALL_TOOLS}

    idx = state["step_index"]
    current_step = state["plan"][idx]

    user_msg = None
    for m in reversed(state["messages"]):
        if isinstance(m, HumanMessage):
            user_msg = m
            break

    exec_messages = [
        SystemMessage(content=EXECUTOR_SYSTEM),
        HumanMessage(content=(
            f"Original user question: {user_msg.content if user_msg else 'N/A'}\n\n"
            f"Your current task (step {idx + 1}): {current_step}"
        )),
    ]

    trace_messages = []

    for _ in range(5):
        response = llm_with_tools.invoke(exec_messages)
        exec_messages.append(response)

        if not response.tool_calls:
            break

        for tc in response.tool_calls:
            tool_fn = tool_map.get(tc["name"])
            if tool_fn:
                result = tool_fn.invoke(tc["args"])
                trace_messages.append(AIMessage(
                    content=f"[Executor] Step {idx+1}: calling {tc['name']}({tc['args']}) -> {result}"
                ))
            else:
                result = f"Unknown tool: {tc['name']}"
            exec_messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))

    step_result = response.content or "(no result)"

    new_results = list(state["step_results"]) + [step_result]
    trace_messages.append(AIMessage(
        content=f"[Executor] Step {idx+1} result: {step_result}"
    ))

    return {
        "step_index": idx + 1,
        "step_results": new_results,
        "messages": trace_messages,
    }


def synthesize(state: AgentState) -> dict[str, Any]:
    """Combine all step results into a final answer."""
    llm = ChatOllama(model="qwen3:8b")

    user_msg = None
    for m in reversed(state["messages"]):
        if isinstance(m, HumanMessage):
            user_msg = m
            break

    results_text = "\n".join(
        f"Step {i+1}: {r}" for i, r in enumerate(state["step_results"])
    )

    response = llm.invoke([
        SystemMessage(content=SYNTHESIZER_SYSTEM),
        HumanMessage(content=(
            f"Original question: {user_msg.content if user_msg else 'N/A'}\n\n"
            f"Step results:\n{results_text}\n\n"
            f"Please compose the final answer."
        )),
    ])

    answer = response.content or ""
    return {
        "final_answer": answer,
        "messages": [AIMessage(content=answer)],
    }


# ---------------------------------------------------------------------------
# Conditional edges
# ---------------------------------------------------------------------------

def should_continue(state: AgentState) -> str:
    """Return 'execute' if there are more steps, otherwise 'synthesize'."""
    if state["step_index"] < len(state["plan"]):
        return "execute"
    return "synthesize"


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_graph():
    """Assemble and compile the Planner + Executor state graph."""
    graph = StateGraph(AgentState)

    graph.add_node("planner", plan_step)
    graph.add_node("executor", execute_step)
    graph.add_node("synthesizer", synthesize)

    graph.set_entry_point("planner")

    graph.add_conditional_edges(
        "planner",
        should_continue,
        {"execute": "executor", "synthesize": "synthesizer"},
    )
    graph.add_conditional_edges(
        "executor",
        should_continue,
        {"execute": "executor", "synthesize": "synthesizer"},
    )
    graph.add_edge("synthesizer", END)

    return graph.compile()
