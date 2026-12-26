"""Model registry, the OpenAI-compatible client, and routing sessions to models."""

from __future__ import annotations

import json

import httpx
import pytest
from fakes import FakeClient, text_response, tool_response
from fastapi.testclient import TestClient

from agent.agent import Agent
from agent.config import Settings
from agent.models import ModelRegistry, ModelSpec, make_client
from agent.openai_client import OpenAIClient, to_openai_messages
from agent.session import SessionManager
from agent.tracing import Tracer
from server import create_app

# ---- registry --------------------------------------------------------------------

def test_registry_loads_file_and_falls_back_to_ollama(tmp_path):
    path = tmp_path / "models.json"
    path.write_text(json.dumps({"models": {
        "remote": {"backend": "openai", "model": "m", "base_url": "http://x/v1"},
    }}), encoding="utf-8")
    registry = ModelRegistry.load(path)

    assert registry.names() == ["remote"]
    assert registry.get("remote").base_url == "http://x/v1"
    unknown = registry.get("qwen3:8b")
    assert (unknown.backend, unknown.model) == ("ollama", "qwen3:8b")
    assert ModelRegistry.load(tmp_path / "missing.json").names() == []


def test_spec_validation():
    with pytest.raises(ValueError, match="backend"):
        ModelSpec(name="x", backend="grpc")
    with pytest.raises(ValueError, match="base_url"):
        ModelSpec(name="x", backend="openai")


def test_api_key_comes_from_named_env_var(monkeypatch):
    monkeypatch.setenv("MY_KEY", "secret")
    spec = ModelSpec(name="x", backend="openai", base_url="http://x/v1", api_key_env="MY_KEY")
    assert spec.api_key == "secret"
    assert "secret" not in json.dumps(spec.public())


# ---- message translation ----------------------------------------------------------

def test_tool_calls_get_ids_and_results_are_linked():
    history = [
        {"role": "user", "content": "add and fetch"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "add", "arguments": {"a": 1, "b": 2}}},
            {"function": {"name": "fetch_page", "arguments": {"url": "u"}}},
        ]},
        {"role": "tool", "content": "3"},
        {"role": "tool", "content": "page"},
        {"role": "tool", "content": "orphan"},  # its call was trimmed from the context
    ]
    out = to_openai_messages(history)

    calls = out[1]["tool_calls"]
    assert [c["id"] for c in calls] == ["call_1", "call_2"]
    assert calls[0] == {"id": "call_1", "type": "function",
                        "function": {"name": "add", "arguments": '{"a": 1, "b": 2}'}}
    assert out[1]["content"] is None
    assert out[2] == {"role": "tool", "tool_call_id": "call_1", "content": "3"}
    assert out[3]["tool_call_id"] == "call_2"
    assert out[4] == {"role": "user", "content": "[tool result]\norphan"}


# ---- OpenAI client against a mock server --------------------------------------------

def mock_server(replies: list, seen: list) -> httpx.Client:
    """Answers /chat/completions with the next reply: a dict (JSON) or a list of SSE events."""
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        reply = replies.pop(0)
        if isinstance(reply, list):
            body = "".join(f"data: {json.dumps(e)}\n\n" for e in reply) + "data: [DONE]\n\n"
            return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=reply)
    return httpx.Client(transport=httpx.MockTransport(handler))


def completion(content="", tool_calls=None, prompt=10, completion_tokens=5) -> dict:
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = [
            {"id": f"x{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
            for i, (n, a) in enumerate(tool_calls)
        ]
    return {"choices": [{"message": message}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": completion_tokens}}


def test_chat_request_and_response_translation():
    seen = []
    client = OpenAIClient("m", "http://srv/v1",
                          http=mock_server([completion(tool_calls=[("add", {"a": 1, "b": 2})])], seen))
    tools = [{"type": "function", "function": {"name": "add", "parameters": {}}}]

    response = client.chat([{"role": "user", "content": "1+2"}], tools)

    assert seen[0]["model"] == "m" and seen[0]["tools"] == tools
    assert seen[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert response["message"]["tool_calls"] == [{"function": {"name": "add", "arguments": {"a": 1, "b": 2}}}]
    assert (response["prompt_eval_count"], response["eval_count"]) == (10, 5)


def test_stream_assembles_text_and_tool_call_pieces():
    events = [
        {"choices": [{"delta": {"content": "Let me "}}]},
        {"choices": [{"delta": {"content": "add."}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "add", "arguments": '{"a": 1,'}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": ' "b": 2}'}}]}}]},
        {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 3}},
    ]
    seen = []
    client = OpenAIClient("m", "http://srv/v1", http=mock_server([events], seen))

    chunks = list(client.chat_stream([{"role": "user", "content": "1+2"}]))

    assert "".join(c["message"]["content"] for c in chunks) == "Let me add."
    assert chunks[-1]["message"]["tool_calls"] == [{"function": {"name": "add", "arguments": {"a": 1, "b": 2}}}]
    assert chunks[-1]["eval_count"] == 3
    assert seen[0]["stream_options"] == {"include_usage": True}


def test_agent_tool_loop_over_openai_api(registry):
    """A full turn: the tool result goes back linked to its call id."""
    seen = []
    http = mock_server([completion(tool_calls=[("add", {"a": 2, "b": 3})]), completion("It is 5.")], seen)
    agent = Agent(tool_registry=registry, client=OpenAIClient("m", "http://srv/v1", http=http))

    assert agent.chat("2+3?") == "It is 5."
    second = seen[1]["messages"]
    assistant, tool = second[-2], second[-1]
    assert assistant["tool_calls"][0]["function"] == {"name": "add", "arguments": '{"a": 2, "b": 3}'}
    assert tool == {"role": "tool", "tool_call_id": assistant["tool_calls"][0]["id"], "content": "5"}


def test_make_client_picks_backend():
    assert isinstance(make_client(ModelSpec(name="r", backend="openai", base_url="http://x/v1")), OpenAIClient)
    assert make_client(ModelSpec(name="qwen3:8b")).model == "qwen3:8b"


# ---- routing sessions ---------------------------------------------------------------

@pytest.fixture
def two_models(monkeypatch, registry):
    """The default model (Ollama) and "remote" (OpenAI-compatible), both scripted."""
    local, remote = FakeClient([]), FakeClient([])
    monkeypatch.setattr("agent.agent.OllamaClient", lambda **_: local)
    monkeypatch.setattr("agent.session.make_client", lambda spec: remote)
    monkeypatch.setattr("agent.agent.get_default_registry", lambda: registry)
    models = ModelRegistry([ModelSpec(name="remote", backend="openai", model="m", base_url="http://x/v1")])
    return local, remote, models


def test_switching_models_keeps_the_conversation(tmp_db, two_models):
    local, remote, models = two_models
    local.script.append(text_response("Hi, I'm local."))
    remote.script.append(text_response("Hi, I'm remote."))
    mgr = SessionManager(db_path=tmp_db, tracer=Tracer(path=None), registry=models)

    assert mgr.chat("s1", "hello")["reply"] == "Hi, I'm local."
    assert mgr.chat("s1", "who are you?", model="remote")["reply"] == "Hi, I'm remote."

    assert mgr.model_of("s1") == "remote"
    sent = remote.requests[0]
    assert [m["content"] for m in sent if m["role"] != "system"] == ["hello", "Hi, I'm local.", "who are you?"]


def test_no_switch_while_an_approval_is_pending(tmp_db, two_models):
    local, _, models = two_models
    local.script.append(tool_response("delete_file", {"path": "a.txt"}))
    mgr = SessionManager(db_path=tmp_db, tracer=Tracer(path=None), registry=models)

    assert mgr.chat("s1", "delete a.txt")["pending_approval"]
    with pytest.raises(ValueError, match="pending approval"):
        mgr.chat("s1", "hi", model="remote")


def test_api_lists_models_and_routes_requests(tmp_db, two_models, monkeypatch):
    local, remote, models = two_models
    remote.script.append(text_response("remote reply"))
    monkeypatch.setattr("server.is_reachable", lambda spec: spec.backend == "ollama")
    sessions = SessionManager(db_path=tmp_db, tracer=Tracer(path=None), registry=models)
    client = TestClient(create_app(Settings(api_keys="alice:k", db_path=tmp_db), session_mgr=sessions),
                        client=("203.0.113.5", 1))
    auth = {"X-API-Key": "k"}

    listed = client.get("/models", headers=auth).json()
    assert listed["default"] == "qwen3:8b"
    assert [(m["name"], m["reachable"]) for m in listed["models"]] == [("qwen3:8b", True), ("remote", False)]

    reply = client.post("/chat", headers=auth, json={"session_id": "s", "message": "hi", "model": "remote"})
    assert reply.json()["reply"] == "remote reply" and reply.json()["model"] == "remote"

    unknown = client.post("/chat", headers=auth, json={"session_id": "s", "message": "hi", "model": "llama3:70b"})
    assert unknown.status_code == 400
