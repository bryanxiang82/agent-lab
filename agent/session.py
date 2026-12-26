"""Session manager — ties Agent instances to persistent MemoryStore."""

from __future__ import annotations

import json
from typing import Any, Iterable

import agent.builtin_tools  # noqa: F401 — registers tools on import

from .agent import Agent
from .memory import MemoryStore
from .models import ModelRegistry, make_client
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
    - A turn paused for approval is saved too, so it survives a restart.
    """

    def __init__(
        self,
        model: str = "qwen3:8b",
        db_path: str | None = None,
        tracer: Tracer | None = None,
        extra_tools: Iterable[ToolDef] = (),
        registry: ModelRegistry | None = None,
    ):
        """model: the default model name; registry: how to reach each model."""
        self.model = model
        self.registry = registry or ModelRegistry()
        self.memory = MemoryStore(db_path) if db_path else MemoryStore()
        self.tracer = tracer or Tracer()
        self.extra_tools = list(extra_tools)
        self._agents: dict[str, Agent] = {}
        self._agent_models: dict[str, str] = {}

    def _get_or_create_agent(self, session_id: str, model: str | None = None) -> Agent:
        """The session's agent. A different model than before gets a new agent;
        the conversation carries over from the database."""
        current = self._agent_models.get(session_id)
        model = model or current or self.model
        if session_id in self._agents and model == current:
            return self._agents[session_id]
        if session_id in self._agents and self._agents[session_id].pending:
            raise ValueError("Resolve the pending approval before switching models.")

        spec = self.registry.get(model)
        bot = Agent(
            model=spec.model,
            base_url=spec.base_url,
            # Ollama models build their own client (tests replace it).
            client=make_client(spec) if spec.backend != "ollama" else None,
            memory=self.memory,
            extra_tools=self.extra_tools,
            tracer=self.tracer,
            session_id=session_id,
        )

        saved_history = self.memory.load_history(session_id)
        if saved_history:
            bot.history.messages.extend(saved_history)
        bot.restore_pending(self.memory.load_pending(session_id))

        self._agents[session_id] = bot
        self._agent_models[session_id] = model
        return bot

    def model_of(self, session_id: str) -> str:
        return self._agent_models.get(session_id, self.model)

    def use_model(self, session_id: str, model: str | None) -> None:
        """Switch the session's model now. Raises ValueError while an approval is pending."""
        self._get_or_create_agent(session_id, model)

    def chat(self, session_id: str, message: str, model: str | None = None) -> dict[str, Any]:
        """Process a user message and return the response with metadata.

        Returns a dict with:
          - reply: the assistant's final text ("" if paused for approval)
          - tool_calls: list of tool calls made during this turn
          - pending_approval: the tool call waiting for approval, or None
        """
        bot = self._get_or_create_agent(session_id, model)
        history_before = len(bot.history.messages)
        try:
            reply = bot.chat(message)
        finally:
            tool_calls = self._persist(session_id, bot, history_before)
        return {"reply": reply, "tool_calls": tool_calls, "pending_approval": bot.pending}

    def chat_stream(self, session_id: str, message: str, model: str | None = None):
        """Stream a user turn, yielding agent events, then persist to SQLite.

        Yields the same event dicts as Agent.chat_stream.
        """
        bot = self._get_or_create_agent(session_id, model)
        history_before = len(bot.history.messages)
        try:
            yield from bot.chat_stream(message)
        finally:
            self._persist(session_id, bot, history_before)

    def resolve(self, session_id: str, approval_id: str, approved: bool) -> dict[str, Any]:
        """Approve or reject the pending tool call and continue the turn.

        Raises ApprovalError if approval_id doesn't match the pending call.
        """
        bot = self._get_or_create_agent(session_id)
        history_before = len(bot.history.messages)
        try:
            reply = bot.resolve(approval_id, approved)
        finally:
            tool_calls = self._persist(session_id, bot, history_before)
        return {"reply": reply, "tool_calls": tool_calls, "pending_approval": bot.pending}

    def resolve_stream(self, session_id: str, approval_id: str, approved: bool):
        """Like resolve(), streaming events. Validates before returning the stream,
        so a stale approval_id raises ApprovalError immediately."""
        bot = self._get_or_create_agent(session_id)
        events = bot.resolve_stream(approval_id, approved)
        history_before = len(bot.history.messages)

        def stream():
            try:
                yield from events
            finally:
                self._persist(session_id, bot, history_before)

        return stream()

    def get_pending(self, session_id: str) -> dict[str, Any] | None:
        return self._get_or_create_agent(session_id).pending

    def _persist(self, session_id: str, bot: Agent, history_before: int) -> list[dict]:
        """Save messages added since history_before, plus the paused-turn state.

        Returns the tool calls the assistant made in those messages.
        """
        tool_calls_made: list[dict] = []
        for msg in bot.history.messages[history_before:]:
            role = msg["role"]
            content = msg.get("content", "")
            if role == "assistant":
                tcs = _normalize_tool_calls(msg.get("tool_calls"))
                self.memory.save_message(session_id, role, content, tcs)
                tool_calls_made.extend(tcs or [])
            elif role in ("user", "tool"):
                self.memory.save_message(session_id, role, content)
        self.memory.save_pending(session_id, bot.pending_state())
        return tool_calls_made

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
        self._agent_models.pop(session_id, None)
        deleted = self.memory.delete_session(session_id)
        return deleted > 0
