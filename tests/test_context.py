from __future__ import annotations

import pytest

from agent.context import ContextBuilder, estimate_messages, estimate_tokens, split_turns


def turn(question: str, answer: str, tool_result: str | None = None) -> list[dict]:
    msgs = [{"role": "user", "content": question}]
    if tool_result is not None:
        msgs.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "search", "arguments": {}}}],
        })
        msgs.append({"role": "tool", "content": tool_result})
    msgs.append({"role": "assistant", "content": answer})
    return msgs


def history(*turns: list[dict]) -> list[dict]:
    return [{"role": "system", "content": "ignored"}] + [m for t in turns for m in t]


class RecordingSummarizer:
    def __init__(self, result: str = "SUMMARY", fail: bool = False):
        self.result = result
        self.fail = fail
        self.calls: list[tuple[str, str]] = []

    def __call__(self, previous: str, transcript: str) -> str:
        self.calls.append((previous, transcript))
        if self.fail:
            raise RuntimeError("model down")
        return f"{self.result}{len(self.calls)}"


def test_estimate_tokens_english_and_chinese():
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd" * 10) == 10
    assert estimate_tokens("你好世界") == 4
    assert estimate_tokens("hi 你好") == 2 + 1  # 3 latin chars -> 1, 2 CJK -> 2


def test_estimate_messages_counts_overhead_and_tool_calls():
    plain = estimate_messages([{"role": "user", "content": "abcd"}])
    with_tools = estimate_messages([{
        "role": "assistant",
        "content": "abcd",
        "tool_calls": [{"function": {"name": "x", "arguments": {}}}],
    }])
    assert plain == 4 + 1
    assert with_tools > plain


def test_split_turns_keeps_tool_call_with_result():
    turns = split_turns(history(turn("q1", "a1", tool_result="r1"), turn("q2", "a2")))

    assert len(turns) == 2
    assert [m["role"] for m in turns[0]] == ["user", "assistant", "tool", "assistant"]
    assert [m["role"] for m in turns[1]] == ["user", "assistant"]


def test_under_budget_passes_messages_through():
    h = history(turn("q1", "a1", tool_result="r" * 1000), turn("q2", "a2"))
    builder = ContextBuilder(budget=10_000)

    messages = builder.build("SYS", h)

    assert messages[0] == {"role": "system", "content": "SYS"}
    assert messages[1:] == h[1:]
    assert builder.stats["summarized"] is False


def test_old_tool_results_are_shortened_first():
    big = "r" * 2000
    h = history(turn("q1", "a1", tool_result=big), turn("q2", "a2"), turn("q3", "a3"))
    summarizer = RecordingSummarizer()
    builder = ContextBuilder(budget=200, tool_result_chars=50, summarize=summarizer)

    messages = builder.build("SYS", h)

    tool_msg = next(m for m in messages if m["role"] == "tool")
    assert tool_msg["content"].endswith("...[truncated]")
    assert len(tool_msg["content"]) < 100
    assert summarizer.calls == []


def test_over_budget_summarizes_oldest_and_keeps_recent_turns():
    turns = [turn(f"question {i} " + "x" * 200, f"answer {i}") for i in range(6)]
    h = history(*turns)
    summarizer = RecordingSummarizer()
    builder = ContextBuilder(budget=300, keep_recent_turns=2, summarize=summarizer)

    messages = builder.build("SYS", h, facts=["User's name is Bryan"])

    system = messages[0]["content"]
    assert system.startswith("SYS")
    assert "- User's name is Bryan" in system
    assert "Summary of earlier conversation:\nSUMMARY" in system
    assert messages[-4:] == turns[4] + turns[5]
    assert len(summarizer.calls) == 1
    assert "question 0" in summarizer.calls[0][1]
    assert builder.stats["summarized"] is True
    assert builder.stats["estimated_tokens"] <= 300


def test_each_turn_is_summarized_only_once():
    turns = [turn(f"question {i} " + "x" * 200, f"answer {i}") for i in range(6)]
    summarizer = RecordingSummarizer()
    builder = ContextBuilder(budget=300, summarize=summarizer)

    builder.build("SYS", history(*turns))
    calls_after_first = len(summarizer.calls)
    builder.build("SYS", history(*turns))

    assert len(summarizer.calls) == calls_after_first
    transcripts = " ".join(t for _, t in summarizer.calls)
    for i in range(builder.summarized_turns):
        assert transcripts.count(f"question {i} ") == 1


def test_summary_failure_falls_back_to_dropping_turns():
    turns = [turn(f"question {i} " + "x" * 200, f"answer {i}") for i in range(6)]
    builder = ContextBuilder(budget=300, summarize=RecordingSummarizer(fail=True))

    messages = builder.build("SYS", history(*turns))

    assert builder.summary == ""
    assert builder.stats["dropped_turns"] > 0
    assert messages[-4:] == turns[4] + turns[5]
    assert "Summary" not in messages[0]["content"]


def test_reset_history_resets_summary():
    turns = [turn(f"question {i} " + "x" * 200, f"answer {i}") for i in range(6)]
    builder = ContextBuilder(budget=300, summarize=RecordingSummarizer())
    builder.build("SYS", history(*turns))
    assert builder.summarized_turns > 0

    builder.build("SYS", history(turn("fresh", "start")))

    assert builder.summary == ""
    assert builder.summarized_turns == 0


@pytest.mark.parametrize("keep", [1, 3])
def test_recent_turns_survive_even_when_over_budget(keep):
    turns = [turn("q" + "x" * 400, "a") for _ in range(4)]
    builder = ContextBuilder(budget=10, keep_recent_turns=keep, summarize=RecordingSummarizer())

    messages = builder.build("SYS", history(*turns))

    expected = [m for t in turns[-keep:] for m in t]
    assert messages[-len(expected):] == expected
