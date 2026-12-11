"""Core agent loop — reason, act (tool call), observe, repeat."""

from __future__ import annotations

import json
import time
from typing import Any, Iterable

from .chat_history import ChatHistory
from .client import DEFAULT_NUM_CTX, OllamaClient
from .context import ContextBuilder, estimate_tokens
from .memory import MemoryStore
from .tools import ToolDef, ToolParam, ToolRegistry, get_default_registry
from .tracing import Tracer, TurnTrace

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful AI assistant. "
    "When the user's question can be answered by calling a tool, "
    "use the appropriate tool. Otherwise answer directly."
)

MEMORY_PROMPT = (
    "When the user tells you something lasting about themselves, such as their "
    "name, role, or preferences, call remember_fact to save it."
)

SUMMARY_PROMPT = (
    "You maintain a running summary of a conversation between a user and an AI "
    "assistant. Merge the new messages into the current summary and reply with "
    "the updated summary only, in exactly this format:\n"
    "User details:\n"
    "- one line per thing the user said about themselves (name, job, preferences)\n"
    "Conversation so far:\n"
    "- one line per topic, with key answers, decisions and numbers\n\n"
    "Copy every line from the current 'User details' section unless the user "
    "corrected it. Keep the whole summary under 150 words."
)

REPLY_RESERVE_TOKENS = 1024


class Agent:
    """A single-turn or multi-turn agent that talks to an LLM and can call tools.

    The main loop:
      1. Send the (compacted) chat history to the LLM.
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
        num_ctx: int = DEFAULT_NUM_CTX,
        context_budget: int | None = None,
        memory: MemoryStore | None = None,
        extra_tools: Iterable[ToolDef] = (),
        tracer: Tracer | None = None,
        session_id: str = "default",
    ):
        self.client = OllamaClient(model=model, base_url=base_url, think=think, num_ctx=num_ctx)
        self.history = ChatHistory()
        self.max_tool_rounds = max_tool_rounds
        self.memory = memory
        self.tracer = tracer
        self.session_id = session_id
        self.last_trace: TurnTrace | None = None
        self._trace: TurnTrace | None = None

        self.tools = tool_registry or get_default_registry()
        extra_tools = list(extra_tools)
        if memory is not None:
            extra_tools.append(self._remember_fact_tool())
        if extra_tools:
            self.tools = self.tools.copy()
            for tool_def in extra_tools:
                self.tools.register(tool_def)

        self.system_prompt = system_prompt
        if memory is not None and system_prompt:
            self.system_prompt = f"{system_prompt} {MEMORY_PROMPT}"
        if self.system_prompt:
            self.history.add_system(self.system_prompt)

        if context_budget is None:
            schema_tokens = estimate_tokens(json.dumps(self.tools.list_schemas()))
            context_budget = num_ctx - REPLY_RESERVE_TOKENS - schema_tokens
        self.context = ContextBuilder(budget=context_budget, summarize=self._summarize)

    # ---- public API -------------------------------------------------------

    def chat(self, user_input: str, verbose: bool = False) -> str:
        """Process one user turn and return the final assistant text."""
        self.history.add_user(user_input)
        tool_schemas = self.tools.list_schemas() or None
        trace = self._start_trace(user_input)

        content = ""
        try:
            for _ in range(self.max_tool_rounds):
                messages = self._build_context(trace)
                started = time.perf_counter()
                response = self.client.chat(messages=messages, tools=tool_schemas)
                self._record_llm(trace, started, response, messages)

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
                messages = self._build_context(trace)
                started = time.perf_counter()
                last_chunk: Any = None

                for chunk in self.client.chat_stream(messages, tool_schemas):
                    last_chunk = chunk
                    message = chunk.get("message", chunk)
                    delta = message.get("content") or ""
                    if delta:
                        content += delta
                        yield {"type": "token", "text": delta}
                    if message.get("tool_calls"):
                        tool_calls.extend(message["tool_calls"])

                self._record_llm(trace, started, last_chunk, messages)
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
        """Clear conversation history (keeps system prompt and saved facts)."""
        system_msgs = [m for m in self.history.messages if m["role"] == "system"]
        self.history.clear()
        for m in system_msgs:
            self.history.messages.append(m)
        self.context.reset()

    def facts(self) -> list[str]:
        return self.memory.list_facts(self.session_id) if self.memory else []

    # ---- context ----------------------------------------------------------

    def _build_context(self, trace: TurnTrace | None) -> list[dict]:
        messages = self.context.build(self.system_prompt, self.history.messages, self.facts())
        if trace:
            trace.record_context(self.context.stats)
        return messages

    def _summarize(self, previous: str, transcript: str) -> str:
        started = time.perf_counter()
        response = self.client.chat(messages=[
            {"role": "system", "content": SUMMARY_PROMPT},
            {"role": "user", "content": (
                f"Current summary:\n{previous or '(none)'}\n\nNew messages:\n{transcript}"
            )},
        ])
        if self._trace:
            self._trace.record_llm(
                time.perf_counter() - started,
                prompt_tokens=response.get("prompt_eval_count"),
                completion_tokens=response.get("eval_count"),
                kind="summary",
            )
        message = response.get("message", response)
        return message.get("content") or ""

    def _remember_fact_tool(self) -> ToolDef:
        def remember_fact(fact: str) -> str:
            if self.memory.add_fact(self.session_id, fact):
                return f"Saved: {fact}"
            return f"Already known: {fact}"

        return ToolDef(
            name="remember_fact",
            description=(
                "Save a lasting fact about the user (name, role, preferences) "
                "so it is remembered in future conversations."
            ),
            params=[ToolParam(
                name="fact",
                description="The fact, as a short sentence, e.g. 'User's name is Bryan'",
            )],
            func=remember_fact,
        )

    # ---- tools ------------------------------------------------------------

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

    # ---- tracing ----------------------------------------------------------

    def _start_trace(self, user_input: str) -> TurnTrace | None:
        if self.tracer is None:
            return None
        self._trace = self.tracer.start_turn(self.session_id, user_input)
        return self._trace

    def _record_llm(
        self,
        trace: TurnTrace | None,
        started: float,
        response: Any,
        messages: list[dict],
    ) -> None:
        if trace is None:
            return
        response = response or {}
        trace.record_llm(
            time.perf_counter() - started,
            prompt_tokens=response.get("prompt_eval_count"),
            completion_tokens=response.get("eval_count"),
            estimated_tokens=self.context.stats.get("estimated_tokens"),
            messages_sent=len(messages),
        )

    def _finish_trace(self, trace: TurnTrace | None, reply: str) -> None:
        self._trace = None
        if trace is None or self.tracer is None:
            return
        self.last_trace = self.tracer.finish(trace, reply)
