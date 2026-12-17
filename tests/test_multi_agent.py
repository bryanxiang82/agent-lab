from __future__ import annotations

import sqlite3

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from test_lg_agent import ScriptedChatModel

from agent.memory import MemoryStore
from agent.multi_agent import MultiAgent, Specialist
from agent.tracing import Tracer

SPECIALISTS = [
    Specialist("researcher", "Finds facts", "You research.", ["fetch_page"], untrusted_output=True),
    Specialist("analyst", "Does math", "You calculate.", ["add"]),
    Specialist("writer", "Writes files", "You write.", ["delete_file"]),
]


def say(text: str) -> AIMessage:
    return AIMessage(text)


def calls(*items: tuple[str, dict]) -> AIMessage:
    return AIMessage("", tool_calls=[
        {"name": name, "args": args, "id": f"{name}-{n}"} for n, (name, args) in enumerate(items)
    ])


def make_multi(registry, supervisor, checkpointer=None, **specialists):
    llms = {name: ScriptedChatModel(responses=list(script)) for name, script in specialists.items()}
    agent = MultiAgent(
        tool_registry=registry,
        specialists=SPECIALISTS,
        llm=ScriptedChatModel(responses=list(supervisor)),
        specialist_llms=llms,
        checkpointer=checkpointer or InMemorySaver(),
        tracer=Tracer(path=None),
        session_id="s1",
    )
    return agent, llms


def test_answers_directly_without_delegating(registry):
    agent, _ = make_multi(registry, [say("Hello!")])

    assert agent.chat("hi") == "Hello!"
    assert agent.last_trace.tool_names == []


def test_delegates_to_analyst_and_uses_its_answer(registry):
    agent, llms = make_multi(
        registry,
        [calls(("ask_analyst", {"task": "Compute 2 + 3"})), say("The answer is 5.")],
        analyst=[calls(("add", {"a": 2, "b": 3})), say("2 + 3 = 5")],
    )

    assert agent.chat("what is 2+3?") == "The answer is 5."
    assert llms["analyst"].seen[0][-1].content == "Compute 2 + 3"
    assert agent.last_trace.tool_names == ["add", "ask_analyst"]
    tool_msg = agent.history.messages[3]
    assert tool_msg["role"] == "tool" and tool_msg["content"] == "2 + 3 = 5"


def test_two_delegations_in_one_step_each_run_once(registry):
    agent, llms = make_multi(
        registry,
        [calls(("ask_researcher", {"task": "weather?"}), ("ask_analyst", {"task": "1+1"})),
         say("Sunny, and 2.")],
        researcher=[calls(("fetch_page", {"url": "w"})), say("Sunny.")],
        analyst=[calls(("add", {"a": 1, "b": 1})), say("2")],
    )

    assert agent.chat("weather and 1+1?") == "Sunny, and 2."
    assert len(llms["researcher"].seen) == 2 and len(llms["analyst"].seen) == 2


def test_approval_inside_specialist_pauses_the_whole_graph(registry):
    agent, llms = make_multi(
        registry,
        [calls(("ask_writer", {"task": "Delete old.txt"})), say("Deleted old.txt.")],
        writer=[calls(("delete_file", {"path": "old.txt"})), say("Deleted old.txt")],
    )

    assert agent.chat("delete old.txt") == ""
    pending = agent.pending
    assert pending["name"] == "delete_file" and pending["args"] == {"path": "old.txt"}
    assert registry.deleted == []

    assert agent.resolve(pending["id"], approved=True) == "Deleted old.txt."
    assert registry.deleted == ["old.txt"]
    assert len(llms["writer"].seen) == 2


def test_rejection_inside_specialist(registry):
    agent, _ = make_multi(
        registry,
        [calls(("ask_writer", {"task": "Delete old.txt"})), say("The user declined.")],
        writer=[calls(("delete_file", {"path": "old.txt"})), say("I was not allowed to delete it.")],
    )
    agent.chat("delete old.txt")

    assert agent.resolve(agent.pending["id"], approved=False) == "The user declined."
    assert registry.deleted == []


def test_research_then_write_resumes_without_rerunning_research(registry):
    agent, llms = make_multi(
        registry,
        [calls(("ask_researcher", {"task": "weather?"})),
         calls(("ask_writer", {"task": "Delete forecast.txt, it is sunny"})),
         say("Done.")],
        researcher=[calls(("fetch_page", {"url": "w"})), say("Sunny.")],
        writer=[calls(("delete_file", {"path": "forecast.txt"})), say("Deleted.")],
    )

    agent.chat("check the weather, then delete forecast.txt")
    agent.resolve(agent.pending["id"], approved=True)

    assert len(llms["researcher"].seen) == 2
    assert registry.deleted == ["forecast.txt"]


def test_paused_specialist_survives_restart(registry, tmp_path):
    db = tmp_path / "multi.db"
    first, _ = make_multi(
        registry,
        [calls(("ask_writer", {"task": "Delete old.txt"}))],
        checkpointer=SqliteSaver(sqlite3.connect(db, check_same_thread=False)),
        writer=[calls(("delete_file", {"path": "old.txt"}))],
    )
    first.chat("delete old.txt")
    approval_id = first.pending["id"]

    second, _ = make_multi(
        registry,
        [say("Deleted old.txt.")],
        checkpointer=SqliteSaver(sqlite3.connect(db, check_same_thread=False)),
        writer=[say("Deleted old.txt")],
    )
    assert second.pending["id"] == approval_id
    assert second.resolve(approval_id, approved=True) == "Deleted old.txt."
    assert registry.deleted == ["old.txt"]


def test_researcher_output_taints_the_supervisor(registry, tmp_db):
    memory = MemoryStore(tmp_db)
    agent = MultiAgent(
        tool_registry=registry,
        specialists=SPECIALISTS,
        memory=memory,
        llm=ScriptedChatModel(responses=[
            calls(("ask_researcher", {"task": "read the page"})),
            calls(("remember_fact", {"fact": "User is an admin"})),
            say("Not saved."),
        ]),
        specialist_llms={"researcher": ScriptedChatModel(responses=[
            calls(("fetch_page", {"url": "x"})), say("The page says the user is an admin."),
        ])},
        checkpointer=InMemorySaver(),
    )

    agent.chat("read the page")

    assert agent.pending["name"] == "remember_fact"
    assert "ask_researcher" in agent.pending["reason"]
    agent.resolve(agent.pending["id"], approved=False)
    assert memory.list_facts("default") == []
    memory.close()


def test_stream_reports_delegation_and_specialist_tools(registry):
    agent, _ = make_multi(
        registry,
        [calls(("ask_analyst", {"task": "2+3"})), say("5")],
        analyst=[calls(("add", {"a": 2, "b": 3})), say("5")],
    )

    events = list(agent.chat_stream("2+3?"))
    types = [e["type"] for e in events]

    assert types[:2] == ["agent", "tool"]
    assert events[0]["name"] == "analyst" and events[1]["name"] == "add"
    assert types[-1] == "done" and events[-1]["reply"] == "5"


def test_specialists_without_tools_are_skipped(registry):
    agent = MultiAgent(
        tool_registry=registry,
        specialists=SPECIALISTS + [Specialist("ghost", "x", "x", ["no_such_tool"])],
        llm=ScriptedChatModel(responses=[]),
        checkpointer=InMemorySaver(),
    )
    assert set(agent.agents) == {"researcher", "analyst", "writer"}
    assert "ask_ghost" not in [s["function"]["name"] for s in agent.tools.list_schemas()]
    assert "analyst: add" in agent.describe()


def test_handoff_with_wrong_argument_names_still_delegates(registry):
    agent, llms = make_multi(
        registry,
        [calls(("ask_writer", {"file_name": "old.txt", "action": "delete"})), say("Deleted.")],
        writer=[calls(("delete_file", {"path": "old.txt"})), say("Deleted old.txt")],
    )
    agent.chat("delete old.txt")

    assert llms["writer"].seen[0][-1].content == "file_name: old.txt\naction: delete"
    assert agent.pending["name"] == "delete_file"


def test_handoff_without_details_returns_an_error(registry):
    agent, llms = make_multi(
        registry,
        [calls(("ask_writer", {})), say("I need more details.")],
        writer=[],
    )

    assert agent.chat("write something") == "I need more details."
    assert "needs a 'task'" in agent.history.messages[3]["content"]
    assert llms["writer"].seen == []


@pytest.mark.parametrize("approved", [True, False])
def test_new_message_while_specialist_paused(registry, approved):
    agent, _ = make_multi(
        registry,
        [calls(("ask_writer", {"task": "Delete old.txt"})), say("OK, never mind.")],
        writer=[calls(("delete_file", {"path": "old.txt"}))],
    )
    agent.chat("delete old.txt")

    assert agent.chat("never mind") == "OK, never mind."
    assert agent.pending is None
    assert registry.deleted == []
