"""Session manager — ties Agent instances to persistent MemoryStore."""

from __future__ import annotations

import json
from typing import Any, Iterable

import agent.builtin_tools  # noqa: F401 — registers tools on import

from .agent import Agent
from .memory import MemoryStore
from .tools import ToolDef
from .tracing import Tracer


def _normalize_tool_calls(tcs: list | None) -> list[dict] | None:
    """Convert Pydantic ToolCall objects to plain dicts for JSON serialization."""
    if not tcs:
        return None
    result = []
    for tc in tcs:
        if isinstance(tc, dict):
            result.append(tc)
        elif hasattr(tc, "model_dump"):
            result.append(tc.model_dump())
        else:
            result.append({"function": {"name": str(tc)}, "arguments": {}})
    return result


class SessionManager:
    """Manages per-session Agent instances with automatic persistence.

    - First message to a new session_id creates a fresh Agent.
    - Returning to an existing session restores history from SQLite.
    - Every message (user, assistant, tool) is auto-saved.
    """

    def __init__(
        self,
        model: str = "qwen3:8b",
        db_path: str | None = None,
        tracer: Tracer | None = None,
        extra_tools: Iterable[ToolDef] = (),
    ):
        self.model = model
        self.memory = MemoryStore(db_path) if db_path else MemoryStore()
        self.tracer = tracer or Tracer()
        self.extra_tools = list(extra_tools)
        self._agents: dict[str, Agent] = {}

    def _get_or_create_agent(self, session_id: str) -> Agent:
        if session_id in self._agents:
            return self._agents[session_id]

        bot = Agent(
            model=self.model,
            memory=self.memory,
            extra_tools=self.extra_tools,
            tracer=self.tracer,
            session_id=session_id,
        )

        saved_history = self.memory.load_history(session_id)
        if saved_history:
            bot.history.messages.extend(saved_history)

        self._agents[session_id] = bot
        return bot

    def chat(self, session_id: str, message: str) -> dict[str, Any]:
        """Process a user message and return the response with metadata.

        Returns a dict with:
          - reply: the assistant's final text
          - tool_calls: list of tool calls made during this turn
        """
        bot = self._get_or_create_agent(session_id)

        history_before = len(bot.history.messages)

        self.memory.save_message(session_id, "user", message)

        reply = bot.chat(message)

        new_messages = bot.history.messages[history_before:]
        tool_calls_made: list[dict] = []
        for msg in new_messages:
            role = msg["role"]
            content = msg.get("content", "")
            tcs = msg.get("tool_calls")

            if role == "assistant":
                tcs_normalized = _normalize_tool_calls(tcs)
                self.memory.save_message(session_id, role, content, tcs_normalized)
                if tcs_normalized:
                    tool_calls_made.extend(tcs_normalized)
            elif role == "tool":
                self.memory.save_message(session_id, role, content)

        return {"reply": reply, "tool_calls": tool_calls_made}

    def chat_stream(self, session_id: str, message: str):
        """Stream a user turn, yielding agent events, then persist to SQLite.

        Yields the same event dicts as Agent.chat_stream. After the stream
        completes, all new assistant/tool messages are saved to memory.
        """
        bot = self._get_or_create_agent(session_id)
        history_before = len(bot.history.messages)

        self.memory.save_message(session_id, "user", message)

        yield from bot.chat_stream(message)

        new_messages = bot.history.messages[history_before:]
        for msg in new_messages:
            role = msg["role"]
            content = msg.get("content", "")
            tcs = msg.get("tool_calls")

            if role == "assistant":
                self.memory.save_message(
                    session_id, role, content, _normalize_tool_calls(tcs)
                )
            elif role == "tool":
                self.memory.save_message(session_id, role, content)

    def get_history(self, session_id: str) -> list[dict[str, Any]]:
        return self.memory.load_history(session_id)

    def get_facts(self, session_id: str) -> list[str]:
        return self.memory.list_facts(session_id)

    def list_sessions(self) -> list[dict[str, Any]]:
        return self.memory.list_sessions()

    def clear_history(self, session_id: str) -> int:
        """Forget the conversation but keep the session's saved facts."""
        if session_id in self._agents:
            self._agents[session_id].reset()
        return self.memory.delete_messages(session_id)

    def delete_session(self, session_id: str) -> bool:
        self._agents.pop(session_id, None)
        deleted = self.memory.delete_session(session_id)
        return deleted > 0
