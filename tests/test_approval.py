from __future__ import annotations

import json

import pytest
from fakes import FakeClient, stream_text, stream_tool, text_response, tool_response

from agent.agent import CANCELLED_RESULT, REJECTED_RESULT, Agent, ApprovalError
from agent.memory import MemoryStore
from agent.session import SessionManager
from agent.tracing import Tracer


def make_agent(registry, script, **kwargs) -> tuple[Agent, FakeClient]:
    agent = Agent(tool_registry=registry, **kwargs)
    fake = FakeClient(script)
    agent.client = fake
    return agent, fake


def roles(agent: Agent) -> list[str]:
    return [m["role"] for m in agent.history.messages]


def two_calls(*calls: tuple[str, dict]) -> dict:
    return {
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": n, "arguments": a}} for n, a in calls],
        },
    }


def test_guarded_tool_pauses_without_running(registry):
    agent, fake = make_agent(registry, [tool_response("delete_file", {"path": "a.txt"})])

    assert agent.chat("delete a.txt") == ""

    assert agent.pending["name"] == "delete_file"
    assert agent.pending["args"] == {"path": "a.txt"}
    assert registry.deleted == []
    assert roles(agent) == ["system", "user", "assistant"]
    assert len(fake.requests) == 1


def test_approve_runs_tool_and_continues(registry):
    agent, fake = make_agent(registry, [
        tool_response("delete_file", {"path": "a.txt"}),
        text_response("Deleted a.txt."),
    ])
    agent.chat("delete a.txt")

    reply = agent.resolve(agent.pending["id"], approved=True)

    assert reply == "Deleted a.txt."
    assert registry.deleted == ["a.txt"]
    assert agent.pending is None
    assert roles(agent) == ["system", "user", "assistant", "tool", "assistant"]
    assert fake.requests[1][-1] == {"role": "tool", "content": "deleted a.txt"}


def test_reject_skips_tool_and_tells_model(registry):
    agent, fake = make_agent(registry, [
        tool_response("delete_file", {"path": "a.txt"}),
        text_response("OK, I won't delete it."),
    ])
    agent.chat("delete a.txt")

    reply = agent.resolve(agent.pending["id"], approved=False)

    assert reply == "OK, I won't delete it."
    assert registry.deleted == []
    assert fake.requests[1][-1] == {"role": "tool", "content": REJECTED_RESULT}


def test_resolve_checks_approval_id(registry):
    agent, _ = make_agent(registry, [tool_response("delete_file", {"path": "a.txt"})])
    with pytest.raises(ApprovalError):
        agent.resolve("anything", approved=True)

    agent.chat("delete a.txt")
    with pytest.raises(ApprovalError):
        agent.resolve("wrong-id", approved=True)
    with pytest.raises(ApprovalError):
        agent.resolve_stream("wrong-id", approved=True)
    assert agent.pending is not None


def test_new_message_cancels_pending_call(registry):
    agent, fake = make_agent(registry, [
        tool_response("delete_file", {"path": "a.txt"}),
        text_response("Sure, what else?"),
    ])
    agent.chat("delete a.txt")

    agent.chat("never mind")

    assert agent.pending is None
    assert registry.deleted == []
    assert roles(agent) == ["system", "user", "assistant", "tool", "user", "assistant"]
    assert agent.history.messages[3]["content"] == CANCELLED_RESULT


def test_free_tools_run_before_the_guarded_one(registry):
    agent, _ = make_agent(registry, [
        two_calls(("add", {"a": 1, "b": 2}), ("delete_file", {"path": "b.txt"})),
        text_response("Done."),
    ])

    agent.chat("add then delete")
    assert agent.history.messages[-1] == {"role": "tool", "content": "3"}
    assert agent.pending["name"] == "delete_file"

    assert agent.resolve(agent.pending["id"], approved=True) == "Done."
    assert registry.deleted == ["b.txt"]


def test_stream_ends_with_approval_event_then_resumes(registry):
    agent, _ = make_agent(registry, [
        stream_tool("delete_file", {"path": "a.txt"}),
        stream_text("Gone", "."),
    ])

    events = list(agent.chat_stream("delete a.txt"))
    assert [e["type"] for e in events] == ["approval_required"]
    assert events[0]["id"] == agent.pending["id"]

    resumed = list(agent.resolve_stream(events[0]["id"], approved=True))
    assert [e["type"] for e in resumed] == ["tool", "token", "token", "done"]
    assert resumed[-1]["reply"] == "Gone."


def test_pending_state_restores_into_a_new_agent(registry):
    first, _ = make_agent(registry, [tool_response("delete_file", {"path": "a.txt"})])
    first.chat("delete a.txt")
    state = json.loads(json.dumps(first.pending_state()))

    second, _ = make_agent(registry, [text_response("Deleted.")])
    second.history.messages = first.history.messages
    second.restore_pending(state)

    assert second.pending == first.pending
    assert second.resolve(state["id"], approved=True) == "Deleted."
    assert registry.deleted == ["a.txt"]


def test_trace_records_approval_decisions(registry, tmp_path):
    trace_path = tmp_path / "traces.jsonl"
    agent, _ = make_agent(
        registry,
        [tool_response("delete_file", {"path": "a.txt"}), text_response("Deleted.")],
        tracer=Tracer(str(trace_path)),
    )
    agent.chat("delete a.txt")
    agent.resolve(agent.pending["id"], approved=True)

    paused, resumed = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    assert [a["decision"] for a in paused["approvals"]] == ["requested"]
    assert paused["tool_calls"] == []
    assert [a["decision"] for a in resumed["approvals"]] == ["approved"]
    assert [t["name"] for t in resumed["tool_calls"]] == ["delete_file"]


# ---- session manager: persistence across restarts --------------------------

@pytest.fixture
def use_fake(monkeypatch, registry):
    """SessionManager agents use the given FakeClient and the test registry."""
    def install(fake: FakeClient) -> FakeClient:
        monkeypatch.setattr("agent.agent.OllamaClient", lambda **_: fake)
        monkeypatch.setattr("agent.agent.get_default_registry", lambda: registry)
        return fake
    return install


def test_paused_turn_survives_restart(tmp_db, use_fake, registry):
    use_fake(FakeClient([tool_response("delete_file", {"path": "a.txt"}), text_response("Deleted.")]))

    first = SessionManager(db_path=tmp_db, tracer=Tracer(path=None))
    result = first.chat("s1", "delete a.txt")
    approval_id = result["pending_approval"]["id"]
    assert result["reply"] == ""
    first.memory.close()

    second = SessionManager(db_path=tmp_db, tracer=Tracer(path=None))
    assert second.get_pending("s1")["id"] == approval_id
    with pytest.raises(ApprovalError):
        second.resolve("s1", "stale-id", approved=True)

    resumed = second.resolve("s1", approval_id, approved=True)

    assert resumed["reply"] == "Deleted."
    assert resumed["pending_approval"] is None
    assert registry.deleted == ["a.txt"]
    assert second.memory.load_pending("s1") is None
    assert [m["role"] for m in second.get_history("s1")] == ["user", "assistant", "tool", "assistant"]
    second.memory.close()


def test_cancelled_results_are_saved_before_the_new_message(tmp_db, use_fake):
    use_fake(FakeClient([tool_response("delete_file", {"path": "a.txt"}), text_response("OK.")]))
    mgr = SessionManager(db_path=tmp_db, tracer=Tracer(path=None))

    mgr.chat("s1", "delete a.txt")
    mgr.chat("s1", "never mind")

    history = mgr.get_history("s1")
    assert [m["role"] for m in history] == ["user", "assistant", "tool", "user", "assistant"]
    assert history[2]["content"] == CANCELLED_RESULT
    mgr.memory.close()


def test_memory_pending_round_trip(tmp_db):
    store = MemoryStore(tmp_db)
    state = {"id": "abc", "queue": [{"name": "delete_file", "args": {"path": "a"}}]}

    store.save_pending("s1", state)
    assert store.load_pending("s1") == state
    store.save_pending("s1", None)
    assert store.load_pending("s1") is None

    store.save_pending("s1", state)
    store.delete_messages("s1")
    assert store.load_pending("s1") is None
    store.close()
