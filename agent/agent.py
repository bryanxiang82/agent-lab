"""Core agent loop — reason, act (tool call), observe, repeat."""

from __future__ import annotations

import json
import time
from typing import Any

from .chat_history import ChatHistory
from .client import OllamaClient
from .tools import ToolRegistry, get_default_registry
from .tracing import Tracer, TurnTrace

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful AI assistant. "
    "When the user's question can be answered by calling a tool, "
    "use the appropriate tool. Otherwise answer directly."
)


class Agent:
    """A single-turn or multi-turn agent that talks to an LLM and can call tools.

    The main loop:
      1. Send the current chat history to the LLM.
      2. If the LLM returns tool_calls, execute them and feed results back.
      3. Repeat until the LLM produces a final text answer (no tool calls).
    """

    def __init__(
        self,
        model: str = "qwen3:8b",
        base_url: str | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        tool_registry: ToolRegistry | None = None,
        max_tool_rounds: int = 10,
        think: bool = False,
        tracer: Tracer | None = None,
        session_id: str = "default",
    ):
        self.client = OllamaClient(model=model, base_url=base_url, think=think)
        self.history = ChatHistory()
        self.tools = tool_registry or get_default_registry()
        self.max_tool_rounds = max_tool_rounds
        self.tracer = tracer
        self.session_id = session_id
        self.last_trace: TurnTrace | None = None

        if system_prompt:
            self.history.add_system(system_prompt)

    # ---- public API -------------------------------------------------------

    def chat(self, user_input: str, verbose: bool = False) -> str:
        """Process one user turn and return the final assistant text."""
        self.history.add_user(user_input)
        tool_schemas = self.tools.list_schemas() or None
        trace = self._start_trace(user_input)

        content = ""
        try:
            for _ in range(self.max_tool_rounds):
                started = time.perf_counter()
                response = self.client.chat(
                    messages=self.history.to_list(),
                    tools=tool_schemas,
                )
                self._record_llm(trace, started, response)

                message = response.get("message", response)
                content = message.get("content") or ""
                tool_calls = message.get("tool_calls")

                self.history.add_assistant(content, tool_calls)

                if verbose and content:
                    print(f"  [assistant] {content}")

                if not tool_calls:
                    return content

                for tc in tool_calls:
                    fn_name, fn_args = self._parse_tool_call(tc)
                    if verbose:
                        print(f"  [tool call] {fn_name}({fn_args})")
                    result = self._run_tool(trace, fn_name, fn_args)
                    if verbose:
                        print(f"  [tool result] {result}")

            return content
        finally:
            self._finish_trace(trace, content)

    def chat_stream(self, user_input: str):
        """Process one user turn as a generator of streaming events.

        Yields event dicts:
          - {"type": "token", "text": <delta>}  streamed answer text
          - {"type": "tool", "name": ..., "args": ...}  a tool was called
          - {"type": "done", "reply": <full text>}  final answer complete
        """
        self.history.add_user(user_input)
        tool_schemas = self.tools.list_schemas() or None
        trace = self._start_trace(user_input)

        content = ""
        try:
            for _ in range(self.max_tool_rounds):
                content = ""
                tool_calls: list = []
                started = time.perf_counter()
                last_chunk: Any = None

                for chunk in self.client.chat_stream(self.history.to_list(), tool_schemas):
                    last_chunk = chunk
                    message = chunk.get("message", chunk)
                    delta = message.get("content") or ""
                    if delta:
                        content += delta
                        yield {"type": "token", "text": delta}
                    if message.get("tool_calls"):
                        tool_calls.extend(message["tool_calls"])

                self._record_llm(trace, started, last_chunk)
                self.history.add_assistant(content, tool_calls)

                if not tool_calls:
                    yield {"type": "done", "reply": content}
                    return

                for tc in tool_calls:
                    fn_name, fn_args = self._parse_tool_call(tc)
                    yield {"type": "tool", "name": fn_name, "args": fn_args}
                    self._run_tool(trace, fn_name, fn_args)

            yield {"type": "done", "reply": content}
        finally:
            self._finish_trace(trace, content)

    def reset(self) -> None:
        """Clear conversation history (keeps system prompt)."""
        system_msgs = [m for m in self.history.messages if m["role"] == "system"]
        self.history.clear()
        for m in system_msgs:
            self.history.messages.append(m)

    # ---- internals --------------------------------------------------------

    @staticmethod
    def _parse_tool_call(tc: Any) -> tuple[str, dict]:
        fn = tc.get("function", {})
        fn_args = fn.get("arguments") or {}
        if isinstance(fn_args, str):
            fn_args = json.loads(fn_args)
        return fn.get("name", ""), fn_args

    def _run_tool(self, trace: TurnTrace | None, name: str, args: dict) -> str:
        started = time.perf_counter()
        result = self.tools.call(name, args)
        if trace:
            trace.record_tool(name, args, result, time.perf_counter() - started)
        self.history.add_tool_result(result)
        return result

    def _start_trace(self, user_input: str) -> TurnTrace | None:
        if self.tracer is None:
            return None
        return self.tracer.start_turn(self.session_id, user_input)

    @staticmethod
    def _record_llm(trace: TurnTrace | None, started: float, response: Any) -> None:
        if trace is None:
            return
        response = response or {}
        trace.record_llm(
            time.perf_counter() - started,
            prompt_tokens=response.get("prompt_eval_count"),
            completion_tokens=response.get("eval_count"),
        )

    def _finish_trace(self, trace: TurnTrace | None, reply: str) -> None:
        if trace is None or self.tracer is None:
            return
        self.last_trace = self.tracer.finish(trace, reply)
