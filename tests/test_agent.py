from __future__ import annotations

import json

from fakes import FakeClient, stream_text, stream_tool, text_response, tool_response

from agent.agent import Agent
from agent.memory import MemoryStore
from agent.tools import ToolDef
from agent.tracing import Tracer


def make_agent(registry, script, **kwargs) -> tuple[Agent, FakeClient]:
    agent = Agent(tool_registry=registry, **kwargs)
    fake = FakeClient(script)
    agent.client = fake
    return agent, fake


def roles(agent: Agent) -> list[str]:
    return [m["role"] for m in agent.history.messages]


def test_direct_answer_without_tools(registry):
    agent, fake = make_agent(registry, [text_response("Hello!")])

    assert agent.chat("hi") == "Hello!"
    assert roles(agent) == ["system", "user", "assistant"]
    assert len(fake.requests) == 1


def test_tool_round_then_answer(registry):
    agent, fake = make_agent(registry, [
        tool_response("add", {"a": 2, "b": 3}),
        text_response("2 + 3 = 5"),
    ])

    assert agent.chat("what is 2+3?") == "2 + 3 = 5"
    assert roles(agent) == ["system", "user", "assistant", "tool", "assistant"]
    assert agent.history.messages[3]["content"] == "5"
    assert fake.requests[1][-1] == {"role": "tool", "content": "5"}


def test_string_tool_arguments_are_parsed(registry):
    agent, _ = make_agent(registry, [
        tool_response("add", json.dumps({"a": 1, "b": 1})),
        text_response("2"),
    ])

    agent.chat("1+1")
    assert agent.history.messages[3]["content"] == "2"


def test_max_tool_rounds_stops_a_looping_model(registry):
    looping = [tool_response("add", {"a": 1, "b": 1}) for _ in range(5)]
    agent, fake = make_agent(registry, looping, max_tool_rounds=3)

    agent.chat("loop forever")
    assert len(fake.requests) == 3


def test_stream_event_order(registry):
    agent, _ = make_agent(registry, [
        stream_tool("add", {"a": 2, "b": 2}),
        stream_text("Four", " it is"),
    ])

    events = list(agent.chat_stream("2+2?"))

    assert [e["type"] for e in events] == ["tool", "token", "token", "done"]
    assert events[0] == {"type": "tool", "name": "add", "args": {"a": 2, "b": 2}}
    assert events[-1]["reply"] == "Four it is"
    assert roles(agent) == ["system", "user", "assistant", "tool", "assistant"]


def test_tracer_writes_one_line_per_turn(registry, tmp_path):
    trace_path = tmp_path / "traces.jsonl"
    agent, _ = make_agent(
        registry,
        [tool_response("add", {"a": 2, "b": 3}), text_response("5")],
        tracer=Tracer(str(trace_path)),
        session_id="test-session",
    )

    agent.chat("2+3")

    lines = trace_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    trace = json.loads(lines[0])
    assert trace["session_id"] == "test-session"
    assert trace["reply"] == "5"
    assert [t["name"] for t in trace["tool_calls"]] == ["add"]
    assert trace["tool_calls"][0]["error"] is None
    assert len(trace["llm_calls"]) == 2
    assert trace["llm_calls"][1]["prompt_tokens"] == 10
    assert agent.last_trace.tool_names == ["add"]


def test_tracer_records_stream_tokens_and_tool_errors(registry, tmp_path):
    trace_path = tmp_path / "traces.jsonl"
    agent, _ = make_agent(
        registry,
        [stream_tool("missing_tool", {}), stream_text("sorry")],
        tracer=Tracer(str(trace_path)),
    )

    list(agent.chat_stream("do something"))

    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    assert trace["tool_calls"][0]["error"] == "unknown tool: missing_tool"
    assert trace["llm_calls"][1]["completion_tokens"] == 1
    assert trace["reply"] == "sorry"


def test_remember_fact_reaches_next_system_message(registry, tmp_db):
    memory = MemoryStore(tmp_db)
    agent, fake = make_agent(
        registry,
        [
            tool_response("remember_fact", {"fact": "User's name is Bryan"}),
            text_response("Nice to meet you, Bryan."),
        ],
        memory=memory,
        session_id="s1",
    )

    agent.chat("Hi, I'm Bryan")

    assert memory.list_facts("s1") == ["User's name is Bryan"]
    assert "remember_fact" in [s["function"]["name"] for s in agent.tools.list_schemas()]
    assert "remember_fact" not in [s["function"]["name"] for s in registry.list_schemas()]
    second_system = fake.requests[1][0]["content"]
    assert "Known facts about the user:\n- User's name is Bryan" in second_system
    memory.close()


def test_facts_survive_reset(registry, tmp_db):
    memory = MemoryStore(tmp_db)
    memory.add_fact("s1", "Prefers Go")
    agent, fake = make_agent(registry, [text_response("Go")], memory=memory, session_id="s1")

    agent.reset()
    agent.chat("favorite language?")

    assert "- Prefers Go" in fake.requests[0][0]["content"]
    memory.close()


def test_long_history_triggers_summary_call(registry):
    agent, fake = make_agent(
        registry,
        [text_response("SUMMARY: user asked about x"), text_response("final")],
        context_budget=150,
    )
    for i in range(5):
        agent.history.add_user(f"question {i} " + "x" * 200)
        agent.history.add_assistant(f"answer {i}")

    assert agent.chat("last question") == "final"

    summary_request, chat_request = fake.requests
    assert "running summary" in summary_request[0]["content"]
    assert "Summary of earlier conversation:\nSUMMARY: user asked about x" in chat_request[0]["content"]
    assert len(chat_request) < len(agent.history.messages)


def test_extra_tools_with_raw_schema_are_callable(registry):
    calls = []
    remote = ToolDef(
        name="fs_list_directory",
        description="List a directory",
        schema={"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        func=lambda **kwargs: calls.append(kwargs) or "[FILE] sample.txt",
    )
    agent, fake = make_agent(
        registry,
        [tool_response("fs_list_directory", {"path": "docs"}), text_response("sample.txt")],
        extra_tools=[remote],
    )

    agent.chat("what's in docs?")

    assert calls == [{"path": "docs"}]
    assert agent.history.messages[3]["content"] == "[FILE] sample.txt"
    assert "fs_list_directory" not in [s["function"]["name"] for s in registry.list_schemas()]


def test_no_tracer_means_no_trace(registry):
    agent, _ = make_agent(registry, [text_response("hi")])
    agent.chat("hello")
    assert agent.last_trace is None
