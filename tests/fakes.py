"""Scripted stand-in for OllamaClient so tests run without a model."""

from __future__ import annotations

import copy
from typing import Any


def text_response(content: str, prompt_tokens: int = 10, completion_tokens: int = 5) -> dict:
    return {
        "message": {"role": "assistant", "content": content},
        "done": True,
        "prompt_eval_count": prompt_tokens,
        "eval_count": completion_tokens,
    }


def tool_response(name: str, args: dict) -> dict:
    return {
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": name, "arguments": args}}],
        },
        "done": True,
        "prompt_eval_count": 10,
        "eval_count": 3,
    }


def stream_text(*parts: str) -> list[dict]:
    """Chunks for a streamed text answer; the last chunk carries token counts."""
    chunks = [{"message": {"role": "assistant", "content": p}, "done": False} for p in parts]
    chunks.append({
        "message": {"role": "assistant", "content": ""},
        "done": True,
        "prompt_eval_count": 20,
        "eval_count": len(parts),
    })
    return chunks


def stream_tool(name: str, args: dict) -> list[dict]:
    return [tool_response(name, args)]


class FakeClient:
    """Returns scripted responses in order and records what it was sent.

    For chat(), each script item is one response dict.
    For chat_stream(), each script item is a list of chunk dicts.
    """

    def __init__(self, script: list[Any]):
        self.script = list(script)
        self.requests: list[list[dict]] = []

    def _next(self, messages: list[dict]) -> Any:
        self.requests.append(copy.deepcopy(messages))
        if not self.script:
            raise AssertionError("FakeClient ran out of scripted responses")
        return self.script.pop(0)

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        return self._next(messages)

    def chat_stream(self, messages: list[dict], tools: list[dict] | None = None):
        yield from self._next(messages)
