from __future__ import annotations

import pytest
from fakes import FakeClient, stream_text, text_response, tool_response

from agent.session import SessionManager
from agent.tracing import Tracer


@pytest.fixture
def use_fake(monkeypatch):
    """Make every Agent built by SessionManager use the given FakeClient."""
    def install(fake: FakeClient) -> FakeClient:
        monkeypatch.setattr("agent.agent.OllamaClient", lambda **_: fake)
        return fake
    return install


def make_manager(tmp_db) -> SessionManager:
    return SessionManager(db_path=tmp_db, tracer=Tracer(path=None))


def test_chat_persists_user_tool_and_assistant(tmp_db, use_fake):
    use_fake(FakeClient([
        tool_response("calculate", {"expression": "6*7"}),
        text_response("42"),
    ]))
    mgr = make_manager(tmp_db)

    result = mgr.chat("s1", "6*7?")

    assert result["reply"] == "42"
    assert result["tool_calls"][0]["function"]["name"] == "calculate"
    history = mgr.get_history("s1")
    assert [m["role"] for m in history] == ["user", "assistant", "tool", "assistant"]
    assert history[2]["content"] == "42"
    mgr.memory.close()


def test_chat_stream_persists_after_stream_ends(tmp_db, use_fake):
    use_fake(FakeClient([stream_text("Hel", "lo")]))
    mgr = make_manager(tmp_db)

    events = list(mgr.chat_stream("s1", "hi"))

    assert events[-1] == {"type": "done", "reply": "Hello"}
    assert mgr.get_history("s1") == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hello"},
    ]
    mgr.memory.close()


def test_new_manager_restores_history(tmp_db, use_fake):
    use_fake(FakeClient([text_response("I'm Qwen"), text_response("You asked who I am")]))

    first = make_manager(tmp_db)
    first.chat("s1", "who are you?")
    first.memory.close()

    second = make_manager(tmp_db)
    second.chat("s1", "what did I ask?")
    restored = second._agents["s1"].history.messages

    assert [m["role"] for m in restored] == ["system", "user", "assistant", "user", "assistant"]
    assert restored[1]["content"] == "who are you?"
    second.memory.close()


def test_delete_session(tmp_db, use_fake):
    use_fake(FakeClient([text_response("hi")]))
    mgr = make_manager(tmp_db)
    mgr.chat("s1", "hello")

    assert mgr.delete_session("s1") is True
    assert mgr.get_history("s1") == []
    assert mgr.delete_session("s1") is False
    mgr.memory.close()
