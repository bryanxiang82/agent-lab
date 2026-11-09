"""Context management — keep what is sent to the model within a token budget.

The full conversation history is never modified. ContextBuilder.build()
returns a compacted copy for each LLM call:

  1. A system message: base prompt + saved facts + running summary
  2. Older turns that still fit, with long tool results shortened
  3. The most recent turns, unchanged

When the estimate exceeds the budget, enough of the oldest turns are folded
into the running summary in one model call (or dropped, if that fails).
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Callable, Iterable

# Hiragana/katakana, CJK ideographs, Hangul and full-width forms: about one
# token per character. Other text averages about four characters per token
# (measured 4.0 on English with qwen3:8b).
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uff00-\uffef]")
_CHARS_PER_TOKEN = 4
_MESSAGE_OVERHEAD = 4
# Room left for the summary that replaces folded turns (about 150 words).
_SUMMARY_ALLOWANCE = 200

Summarizer = Callable[[str, str], str]


def estimate_tokens(text: str | None) -> int:
    if not text:
        return 0
    cjk = len(_CJK.findall(text))
    return cjk + math.ceil((len(text) - cjk) / _CHARS_PER_TOKEN)


def _jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    return value


def estimate_messages(messages: Iterable[dict]) -> int:
    total = 0
    for m in messages:
        total += _MESSAGE_OVERHEAD + estimate_tokens(m.get("content"))
        if m.get("tool_calls"):
            total += estimate_tokens(json.dumps(_jsonable(m["tool_calls"]), default=str))
    return total


def split_turns(messages: Iterable[dict]) -> list[list[dict]]:
    """Group messages into turns: a user message plus everything after it.

    System messages are skipped; ContextBuilder writes its own.
    """
    turns: list[list[dict]] = []
    for m in messages:
        if m["role"] == "system":
            continue
        if m["role"] == "user" or not turns:
            turns.append([m])
        else:
            turns[-1].append(m)
    return turns


def format_transcript(messages: Iterable[dict]) -> str:
    lines = []
    for m in messages:
        role = m["role"]
        content = m.get("content") or ""
        if m.get("tool_calls"):
            names = [
                (tc.get("function") or {}).get("name", "?")
                for tc in _jsonable(m["tool_calls"])
            ]
            content = f"{content} [called tools: {', '.join(names)}]".strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines)


class ContextBuilder:
    """Builds the message list for each LLM call within a token budget."""

    def __init__(
        self,
        budget: int,
        keep_recent_turns: int = 2,
        tool_result_chars: int = 300,
        summarize: Summarizer | None = None,
    ):
        self.budget = budget
        self.keep_recent_turns = keep_recent_turns
        self.tool_result_chars = tool_result_chars
        self.summarize = summarize
        self.summary = ""
        self.summarized_turns = 0
        self.stats: dict[str, Any] = {}

    def reset(self) -> None:
        self.summary = ""
        self.summarized_turns = 0

    def build(
        self,
        system_prompt: str,
        history: list[dict],
        facts: Iterable[str] = (),
    ) -> list[dict]:
        facts = list(facts)
        turns = split_turns(history)
        if self.summarized_turns > len(turns):
            self.reset()

        summarized_now = False
        dropped_now = 0
        while True:
            recent_start = max(self.summarized_turns, len(turns) - self.keep_recent_turns)
            older = turns[self.summarized_turns:recent_start]
            recent = turns[recent_start:]

            messages = self._system(system_prompt, facts)
            for turn in older:
                messages.extend(self._shorten(m) for m in turn)
            for turn in recent:
                messages.extend(turn)

            estimated = estimate_messages(messages)
            if estimated <= self.budget or not older:
                break

            batch = older[: self._turns_to_fold(older, estimated)]
            if self._fold_into_summary(batch):
                summarized_now = True
            else:
                dropped_now += len(batch)
            self.summarized_turns += len(batch)

        self.stats = {
            "estimated_tokens": estimated,
            "budget": self.budget,
            "messages_sent": len(messages),
            "summarized": summarized_now,
            "dropped_turns": dropped_now,
            "summarized_turns": self.summarized_turns,
        }
        return messages

    # ---- internals --------------------------------------------------------

    def _system(self, system_prompt: str, facts: list[str]) -> list[dict]:
        parts = [system_prompt] if system_prompt else []
        if facts:
            parts.append("Known facts about the user:\n" + "\n".join(f"- {f}" for f in facts))
        if self.summary:
            parts.append(
                "Earlier parts of this conversation were condensed into the notes "
                "below. The user really did tell you these things; use them when "
                "answering.\nSummary of earlier conversation:\n" + self.summary
            )
        return [{"role": "system", "content": "\n\n".join(parts)}] if parts else []

    def _shorten(self, message: dict) -> dict:
        content = message.get("content") or ""
        if message["role"] != "tool" or len(content) <= self.tool_result_chars:
            return message
        return {**message, "content": content[: self.tool_result_chars] + " ...[truncated]"}

    def _turns_to_fold(self, older: list[list[dict]], estimated: int) -> int:
        """How many of the oldest turns to fold so one summary call is enough."""
        needed = (
            estimated - self.budget - estimate_tokens(self.summary) + _SUMMARY_ALLOWANCE
        )
        removed = 0
        for count, turn in enumerate(older, start=1):
            removed += estimate_messages(self._shorten(m) for m in turn)
            if removed >= needed:
                return count
        return len(older)

    def _fold_into_summary(self, turns: list[list[dict]]) -> bool:
        """Merge turns into the running summary. Returns False if that failed."""
        if self.summarize is None:
            return False
        transcript = format_transcript(self._shorten(m) for turn in turns for m in turn)
        try:
            new_summary = (self.summarize(self.summary, transcript) or "").strip()
        except Exception:  # noqa: BLE001 — compaction must never fail the chat
            return False
        if not new_summary:
            return False
        self.summary = new_summary
        return True
