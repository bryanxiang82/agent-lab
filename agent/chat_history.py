"""Chat history — stores the full conversation including tool interactions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ChatHistory:
    """Ordered list of messages following the OpenAI / Ollama chat format.

    Supported roles: system, user, assistant, tool.
    """

    messages: list[dict[str, Any]] = field(default_factory=list)

    # ---- mutators ---------------------------------------------------------

    def add_system(self, content: str) -> None:
        self.messages.append({"role": "system", "content": content})

    def add_user(self, content: str) -> None:
        self.messages.append({"role": "user", "content": content})

    def add_assistant(self, content: str, tool_calls: list[dict] | None = None) -> None:
        msg: dict[str, Any] = {"role": "assistant", "content": content or ""}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        self.messages.append(msg)

    def add_tool_result(self, content: str) -> None:
        self.messages.append({"role": "tool", "content": content})

    # ---- accessors --------------------------------------------------------

    def to_list(self) -> list[dict[str, Any]]:
        return list(self.messages)

    def last(self) -> dict[str, Any] | None:
        return self.messages[-1] if self.messages else None

    def clear(self) -> None:
        self.messages.clear()

    def __len__(self) -> int:
        return len(self.messages)

    # ---- display ----------------------------------------------------------

    def pretty_print_last(self) -> str:
        """Return a human-readable representation of the last message."""
        msg = self.last()
        if msg is None:
            return ""
        role = msg["role"]
        content = msg.get("content", "")
        tool_calls = msg.get("tool_calls")

        parts: list[str] = []
        if content:
            parts.append(f"[{role}] {content}")
        if tool_calls:
            for tc in tool_calls:
                fn = tc.get("function", {})
                parts.append(f"[{role} -> tool_call] {fn.get('name', '?')}({fn.get('arguments', {})})")
        return "\n".join(parts)
