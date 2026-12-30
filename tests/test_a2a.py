"""A2A mesh: real HTTP between agents (uvicorn in a thread), scripted models.

The client side is the official a2a-sdk client, so these tests also check that
the agents speak the protocol, not just a private dialect.
"""

from __future__ import annotations

import asyncio
import socket
import threading
import time
import uuid

import httpx
import pytest
import uvicorn
from a2a.client import ClientConfig, create_client
from a2a.helpers.proto_helpers import get_artifact_text
from a2a.types.a2a_pb2 import Message, Part, Role, SendMessageRequest, TaskState
from fakes import FakeClient, text_response, tool_response

from agent import a2a
from agent.a2a_mesh import build_mesh_app
from agent.agent import EMPTY_REPLY, Agent
from agent.multi_agent import Specialist

SPECIALISTS = [
    Specialist("researcher", "Finds facts.", "You research.", ["fetch_page"]),
    Specialist("analyst", "Calculates.", "You calculate.", ["add"]),
    Specialist("writer", "Deletes files.", "You manage files.", ["delete_file"]),
]


@pytest.fixture
def mesh(registry, monkeypatch):
    """The mesh on a free port; scripts[name] holds one FakeClient per agent created."""
    monkeypatch.setattr("agent.agent.get_default_registry", lambda: registry)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    scripts: dict[str, list[FakeClient]] = {}
    created: dict[str, list[Agent]] = {}

    def make_agent(name, prompt, tools):
        bot = Agent(system_prompt=prompt, tool_registry=tools, client=scripts[name].pop(0))
        created.setdefault(name, []).append(bot)
        return bot

    app, directory = build_mesh_app(f"http://127.0.0.1:{port}", registry, make_agent, SPECIALISTS)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    yield directory, scripts, created
    server.should_exit = True
    thread.join(timeout=5)


def send(url: str, text: str, task_id: str = "", context_id: str = ""):
    """With the official SDK client: returns the final Task."""
    async def run():
        async with httpx.AsyncClient(timeout=30, trust_env=False) as http:
            client = await create_client(url, client_config=ClientConfig(streaming=False, httpx_client=http))
            message = Message(message_id=uuid.uuid4().hex, role=Role.ROLE_USER, parts=[Part(text=text)],
                              task_id=task_id, context_id=context_id)
            task = None
            async for event in client.send_message(SendMessageRequest(message=message)):
                if event.HasField("task"):
                    task = event.task
            return task
    return asyncio.run(run())


def test_agent_card_is_served(mesh):
    directory, _, _ = mesh
    card = httpx.get(directory["analyst"] + "/.well-known/agent-card.json", trust_env=False).json()
    assert card["name"] == "analyst" and card["description"] == "Calculates."
    [interface] = card["supportedInterfaces"]
    assert interface == {"url": directory["analyst"] + "/", "protocolBinding": "JSONRPC", "protocolVersion": "1.0"}


def test_official_client_gets_the_answer_as_an_artifact(mesh):
    directory, scripts, _ = mesh
    scripts["analyst"] = [FakeClient([text_response("It is 42.")])]
    task = send(directory["analyst"], "6 * 7?")
    assert task.status.state == TaskState.TASK_STATE_COMPLETED
    assert get_artifact_text(task.artifacts[0]) == "It is 42."


def test_agents_ask_each_other_directly(mesh):
    """researcher -> analyst over A2A, no supervisor involved."""
    directory, scripts, created = mesh
    scripts["researcher"] = [FakeClient([
        tool_response("ask_agent", {"agent": "analyst", "task": "Compute 6 * 7."}),
        text_response("The analyst computed 42."),
    ])]
    scripts["analyst"] = [FakeClient([text_response("42")])]

    task = send(directory["researcher"], "Find out 6 * 7.")

    assert get_artifact_text(task.artifacts[0]) == "The analyst computed 42."
    tool_result = created["researcher"][0].history.messages[3]["content"]
    assert "[analyst] 42" in tool_result
    assert created["analyst"][0].history.messages[-2]["content"] == "Compute 6 * 7."


def test_no_loops_back_to_an_agent_in_the_chain(mesh):
    directory, scripts, created = mesh
    scripts["researcher"] = [FakeClient([
        tool_response("ask_agent", {"agent": "analyst", "task": "Compute it."}),
        text_response("Done."),
    ])]
    scripts["analyst"] = [FakeClient([
        tool_response("ask_agent", {"agent": "researcher", "task": "What was the question?"}),
        text_response("I'll answer myself: 42."),
    ])]

    send(directory["researcher"], "Question")

    refused = created["analyst"][0].history.messages[3]["content"]
    assert "already working on this request" in refused and "researcher -> analyst" in refused


def test_delegation_depth_and_unknown_agents():
    [_, ask] = a2a.peer_tools("a", {"a": "http://x/a", "b": "http://x/b", "c": "http://x/c"})
    token = a2a._current_chain.set(["c", "d", "a"])
    try:
        assert "Delegation limit" in ask.func("b", "task")
    finally:
        a2a._current_chain.reset(token)
    assert "Unknown agent 'z'" in ask.func("z", "task")
    assert "Unknown agent 'a'" in ask.func("a", "task")  # not yourself


def test_empty_model_response_is_retried_then_reported(registry):
    retried = Agent(tool_registry=registry, client=FakeClient([text_response(""), text_response("42")]))
    assert retried.chat("6*7?") == "42"
    empty = Agent(tool_registry=registry, client=FakeClient([text_response(""), text_response("")]))
    assert empty.chat("6*7?") == EMPTY_REPLY


def test_no_answer_is_a_failed_task_not_an_empty_success(mesh):
    directory, scripts, _ = mesh
    scripts["analyst"] = [FakeClient([text_response(""), text_response("")])]
    task = send(directory["analyst"], "Question")
    assert task.status.state == TaskState.TASK_STATE_FAILED
    assert "produced no answer" in task.status.message.parts[0].text


def test_approval_becomes_input_required_and_resumes(mesh, registry):
    """A tool needing approval pauses the A2A task; 'approve' in the same task resumes it."""
    directory, scripts, _ = mesh
    scripts["writer"] = [FakeClient([
        tool_response("delete_file", {"path": "old.txt"}),
        text_response("Deleted old.txt."),
    ])]

    paused = send(directory["writer"], "Delete old.txt")
    assert paused.status.state == TaskState.TASK_STATE_INPUT_REQUIRED
    assert "Approval needed to run delete_file" in paused.status.message.parts[0].text
    assert registry.deleted == []

    done = send(directory["writer"], "approve", task_id=paused.id, context_id=paused.context_id)
    assert done.status.state == TaskState.TASK_STATE_COMPLETED
    assert get_artifact_text(done.artifacts[0]) == "Deleted old.txt."
    assert registry.deleted == ["old.txt"]
