from __future__ import annotations

import json
import sqlite3

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import Field

from agent.agent import CANCELLED_RESULT, REJECTED_RESULT, ApprovalError
from agent.lg_agent import LangGraphAgent
from agent.tracing import Tracer


class ScriptedChatModel(BaseChatModel):
    """Returns scripted AIMessages in order and records what it was sent."""

    responses: list = Field(default_factory=list)
    seen: list = Field(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.seen.append(messages)
        if not self.responses:
            raise AssertionError("ScriptedChatModel ran out of responses")
        return ChatResult(generations=[ChatGeneration(message=self.responses.pop(0))])

    @property
    def _llm_type(self) -> str:
        return "scripted"


def say(text: str) -> AIMessage:
    return AIMessage(text)


def call(name: str, args: dict, call_id: str = "call-1") -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": call_id}])


def make_agent(registry, responses, checkpointer=None, **kwargs):
    llm = ScriptedChatModel(responses=list(responses))
    agent = LangGraphAgent(
        tool_registry=registry,
        llm=llm,
        checkpointer=checkpointer or InMemorySaver(),
        **kwargs,
    )
    return agent, llm


def roles(agent) -> list[str]:
    return [m["role"] for m in agent.history.messages]


def test_direct_answer(registry):
    agent, _ = make_agent(registry, [say("Hello!")])

    assert agent.chat("hi") == "Hello!"
    assert roles(agent) == ["system", "user", "assistant"]


def test_tool_round_then_answer(registry):
    agent, llm = make_agent(registry, [call("add", {"a": 2, "b": 3}), say("5")])

    assert agent.chat("2+3?") == "5"
    assert roles(agent) == ["system", "user", "assistant", "tool", "assistant"]
    assert llm.seen[1][-1].content == "5"


def test_guarded_tool_pauses_then_approve(registry):
    agent, _ = make_agent(registry, [call("delete_file", {"path": "a.txt"}), say("Deleted.")])

    assert agent.chat("delete a.txt") == ""
    pending = agent.pending
    assert pending["name"] == "delete_file" and pending["args"] == {"path": "a.txt"}
    assert registry.deleted == []

    assert agent.resolve(pending["id"], approved=True) == "Deleted."
    assert registry.deleted == ["a.txt"]
    assert agent.pending is None


def test_reject_tells_the_model(registry):
    agent, llm = make_agent(registry, [call("delete_file", {"path": "a.txt"}), say("OK, kept it.")])
    agent.chat("delete a.txt")

    assert agent.resolve(agent.pending["id"], approved=False) == "OK, kept it."
    assert registry.deleted == []
    assert llm.seen[1][-1].content == REJECTED_RESULT


def test_free_tool_runs_once_even_though_approval_reruns_a_node(registry):
    calls = []
    registry.get("add").func = lambda a, b: calls.append((a, b)) or str(a + b)
    both = AIMessage("", tool_calls=[
        {"name": "add", "args": {"a": 1, "b": 2}, "id": "c1"},
        {"name": "delete_file", "args": {"path": "b.txt"}, "id": "c2"},
    ])
    agent, _ = make_agent(registry, [both, say("Done.")])

    agent.chat("add then delete")
    agent.resolve(agent.pending["id"], approved=True)

    assert calls == [(1, 2)]
    assert registry.deleted == ["b.txt"]


def test_stale_approval_id_is_rejected(registry):
    agent, _ = make_agent(registry, [call("delete_file", {"path": "a.txt"})])
    with pytest.raises(ApprovalError):
        agent.resolve("x", approved=True)
    agent.chat("delete a.txt")
    with pytest.raises(ApprovalError):
        agent.resolve("wrong", approved=True)


def test_new_message_cancels_pending_call(registry):
    agent, llm = make_agent(registry, [call("delete_file", {"path": "a.txt"}), say("Sure.")])
    agent.chat("delete a.txt")

    assert agent.chat("never mind") == "Sure."

    assert registry.deleted == []
    assert agent.pending is None
    assert roles(agent) == ["system", "user", "assistant", "tool", "user", "assistant"]
    assert agent.history.messages[3]["content"] == CANCELLED_RESULT
    assert len(llm.seen) == 2


def test_paused_turn_survives_restart(registry, tmp_path):
    db = tmp_path / "graph.db"
    first, _ = make_agent(
        registry, [call("delete_file", {"path": "a.txt"})],
        checkpointer=SqliteSaver(sqlite3.connect(db, check_same_thread=False)), session_id="s1",
    )
    first.chat("delete a.txt")
    approval_id = first.pending["id"]

    second, _ = make_agent(
        registry, [say("Deleted.")],
        checkpointer=SqliteSaver(sqlite3.connect(db, check_same_thread=False)), session_id="s1",
    )
    assert second.pending["id"] == approval_id
    assert second.resolve(approval_id, approved=True) == "Deleted."
    assert registry.deleted == ["a.txt"]
    assert roles(second) == ["system", "user", "assistant", "tool", "assistant"]


def test_stream_events(registry):
    agent, _ = make_agent(registry, [call("delete_file", {"path": "a.txt"}), say("Gone.")])

    events = list(agent.chat_stream("delete a.txt"))
    assert [e["type"] for e in events] == ["approval_required"]

    resumed = list(agent.resolve_stream(events[0]["id"], approved=True))
    assert [e["type"] for e in resumed] == ["tool", "token", "done"]
    assert resumed[-1]["reply"] == "Gone."


def test_trace_records_tools_and_approvals(registry, tmp_path):
    path = tmp_path / "traces.jsonl"
    agent, _ = make_agent(
        registry, [call("delete_file", {"path": "a.txt"}), say("Deleted.")], tracer=Tracer(str(path))
    )
    agent.chat("delete a.txt")
    agent.resolve(agent.pending["id"], approved=True)

    paused, resumed = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [a["decision"] for a in paused["approvals"]] == ["requested"]
    assert [a["decision"] for a in resumed["approvals"]] == ["approved"]
    assert [t["name"] for t in resumed["tool_calls"]] == ["delete_file"]
    assert agent.last_trace.tool_names == ["delete_file"]


def test_reset_and_graph_diagram(registry):
    agent, _ = make_agent(registry, [say("one"), say("two")])
    agent.chat("first")

    agent.reset()
    assert roles(agent) == ["system"]
    assert agent.chat("second") == "two"
    assert "approve" in agent.mermaid() and "tools" in agent.mermaid()
