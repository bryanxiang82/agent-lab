from __future__ import annotations

import pytest

from agent.memory import MemoryStore


@pytest.fixture
def store(tmp_db):
    s = MemoryStore(tmp_db)
    yield s
    s.close()


def test_save_and_load_preserves_order(store):
    store.save_message("s1", "user", "hi")
    store.save_message("s1", "assistant", "hello")
    store.save_message("s2", "user", "other session")

    assert store.load_history("s1") == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]


def test_tool_calls_round_trip_as_json(store):
    tool_calls = [{"function": {"name": "calculate", "arguments": {"expression": "1+1"}}}]
    store.save_message("s1", "assistant", "", tool_calls)

    assert store.load_history("s1")[0]["tool_calls"] == tool_calls


def test_list_sessions_counts_messages(store):
    store.save_message("a", "user", "1")
    store.save_message("a", "assistant", "2")
    store.save_message("b", "user", "3")

    counts = {s["session_id"]: s["message_count"] for s in store.list_sessions()}
    assert counts == {"a": 2, "b": 1}


def test_delete_session(store):
    store.save_message("a", "user", "1")
    store.save_message("b", "user", "2")

    assert store.delete_session("a") == 1
    assert store.load_history("a") == []
    assert store.load_history("b") != []
    assert store.delete_session("missing") == 0


def test_facts_are_saved_listed_and_deduplicated(store):
    assert store.add_fact("s1", "User's name is Bryan") is True
    assert store.add_fact("s1", "user's name is bryan") is False
    assert store.add_fact("s1", "  ") is False
    store.add_fact("s1", "Prefers Go")
    store.add_fact("s2", "Other user")

    assert store.list_facts("s1") == ["User's name is Bryan", "Prefers Go"]


def test_delete_messages_keeps_facts(store):
    store.save_message("s1", "user", "hi")
    store.add_fact("s1", "Prefers Go")

    assert store.delete_messages("s1") == 1
    assert store.load_history("s1") == []
    assert store.list_facts("s1") == ["Prefers Go"]


def test_delete_session_also_deletes_facts(store):
    store.save_message("s1", "user", "hi")
    store.add_fact("s1", "Prefers Go")

    assert store.delete_session("s1") == 2
    assert store.list_facts("s1") == []


def test_history_survives_reopen(tmp_db):
    first = MemoryStore(tmp_db)
    first.save_message("s1", "user", "persist me")
    first.close()

    second = MemoryStore(tmp_db)
    try:
        assert second.load_history("s1") == [{"role": "user", "content": "persist me"}]
    finally:
        second.close()
