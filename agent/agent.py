"""Core agent loop — reason, act (tool call), observe, repeat."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Iterable, Iterator

from .chat_history import ChatHistory
from .client import DEFAULT_NUM_CTX, OllamaClient
from .context import ContextBuilder, estimate_tokens
from .memory import MemoryStore
from .safety import SAFETY_PROMPT, approval_reason, wrap_untrusted
from .tools import ToolDef, ToolParam, ToolRegistry, get_default_registry
from .tracing import Tracer, TurnTrace

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful AI assistant. "
    "When the user's question can be answered by calling a tool, "
    "use the appropriate tool. Otherwise answer directly."
)

EMPTY_REPLY = "(The model returned an empty response twice; please rephrase or try again.)"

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

REJECTED_RESULT = json.dumps({"error": "The user declined to run this tool."})
CANCELLED_RESULT = json.dumps(
    {"error": "Not run: the user sent a new message instead of approving this tool."}
)

REPLY_RESERVE_TOKENS = 1024


class ApprovalError(ValueError):
    """Raised when resolving an approval that doesn't match the pending one."""


def make_remember_fact_tool(memory: MemoryStore, session_id: str) -> ToolDef:
    def remember_fact(fact: str) -> str:
        if memory.add_fact(session_id, fact):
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
        sensitive=True,
    )


def build_tool_registry(
    base: ToolRegistry | None,
    extra_tools: Iterable[ToolDef],
    memory: MemoryStore | None,
    session_id: str,
) -> ToolRegistry:
    """Base tools plus extras (e.g. from MCP) and, with memory, remember_fact."""
    tools = base or get_default_registry()
    extra = list(extra_tools)
    if memory is not None:
        extra.append(make_remember_fact_tool(memory, session_id))
    if extra:
        tools = tools.copy()
        for tool_def in extra:
            tools.register(tool_def)
    return tools


def compose_system_prompt(
    system_prompt: str,
    memory: MemoryStore | None,
    injection_defense: bool = True,
    tools: ToolRegistry | None = None,
) -> str:
    parts = [system_prompt] if system_prompt else []
    if tools is not None and system_prompt:
        parts.extend(tools.guidance())
    if memory is not None and system_prompt:
        parts.append(MEMORY_PROMPT)
    if injection_defense and system_prompt:
        parts.append(SAFETY_PROMPT)
    return " ".join(parts)


class Agent:
    """A single-turn or multi-turn agent that talks to an LLM and can call tools.

    The main loop:
      1. Send the (compacted) chat history to the LLM.
      2. If the LLM returns tool_calls, execute them and feed results back.
      3. Repeat until the LLM produces a final text answer (no tool calls).

    Tools marked requires_approval pause the turn instead of running. The
    pending call is exposed as `pending`; call resolve() / resolve_stream()
    with the user's decision to continue the turn.

    With injection_defense (the default), untrusted tool output is wrapped
    and scanned, and sensitive tools need approval once untrusted content has
    been read (see agent/safety.py).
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
        injection_defense: bool = True,
        client: Any = None,
    ):
        """client: a chat client to use instead of Ollama (see agent/models.py)."""
        self.client = client or OllamaClient(model=model, base_url=base_url, think=think, num_ctx=num_ctx)
        self.injection_defense = injection_defense
        self.history = ChatHistory()
        self.max_tool_rounds = max_tool_rounds
        self.memory = memory
        self.tracer = tracer
        self.session_id = session_id
        self.last_trace: TurnTrace | None = None
        self._trace: TurnTrace | None = None
        # Tool calls from the last assistant message that haven't run yet.
        # Each item: {"name", "args"} plus "decision" once the user decided.
        self._queue: list[dict[str, Any]] = []
        self._pending_id: str | None = None

        self.tools = build_tool_registry(tool_registry, extra_tools, memory, session_id)
        self.system_prompt = compose_system_prompt(system_prompt, memory, injection_defense, self.tools)
        if self.system_prompt:
            self.history.add_system(self.system_prompt)

        if context_budget is None:
            schema_tokens = estimate_tokens(json.dumps(self.tools.list_schemas()))
            context_budget = num_ctx - REPLY_RESERVE_TOKENS - schema_tokens
        self.context = ContextBuilder(budget=context_budget, summarize=self._summarize)

    # ---- public API -------------------------------------------------------

    def chat(self, user_input: str, verbose: bool = False) -> str:
        """Process one user turn and return the final assistant text.

        Returns "" if the turn paused for approval; check `pending`.
        """
        return self._collect(self._turn(user_input, stream=False, verbose=verbose))

    def chat_stream(self, user_input: str) -> Iterator[dict]:
        """Process one user turn as a generator of streaming events.

        Yields event dicts:
          - {"type": "token", "text": <delta>}  streamed answer text
          - {"type": "tool", "name": ..., "args": ...}  a tool is running
          - {"type": "approval_required", "id", "name", "args"}  paused; last event
          - {"type": "done", "reply": <full text>}  final answer complete
        """
        return self._turn(user_input, stream=True)

    def resolve(self, approval_id: str, approved: bool, verbose: bool = False) -> str:
        """Apply the user's decision to the pending tool call and continue."""
        return self._collect(self._resume(approval_id, approved, stream=False, verbose=verbose))

    def resolve_stream(self, approval_id: str, approved: bool) -> Iterator[dict]:
        """Like resolve(), but streams the rest of the turn as events."""
        self._check_pending(approval_id)
        return self._resume(approval_id, approved, stream=True)

    @property
    def pending(self) -> dict[str, Any] | None:
        """The tool call waiting for approval: {"id", "name", "args"}, or None."""
        if self._pending_id is None:
            return None
        call = self._queue[0]
        return {
            "id": self._pending_id,
            "name": call["name"],
            "args": call["args"],
            "reason": call.get("reason", ""),
        }

    def pending_state(self) -> dict[str, Any] | None:
        """Everything needed to restore a paused turn, for persistence."""
        if self._pending_id is None:
            return None
        return {"id": self._pending_id, "queue": self._queue}

    def restore_pending(self, state: dict[str, Any] | None) -> None:
        self._queue = list(state["queue"]) if state else []
        self._pending_id = state["id"] if state else None

    def reset(self) -> None:
        """Clear conversation history (keeps system prompt and saved facts)."""
        system_msgs = [m for m in self.history.messages if m["role"] == "system"]
        self.history.clear()
        for m in system_msgs:
            self.history.messages.append(m)
        self.context.reset()
        self.restore_pending(None)

    def facts(self) -> list[str]:
        return self.memory.list_facts(self.session_id) if self.memory else []

    # ---- turn loop --------------------------------------------------------

    @staticmethod
    def _collect(events: Iterator[dict]) -> str:
        reply = ""
        for event in events:
            if event["type"] == "done":
                reply = event["reply"]
        return reply

    def _turn(self, user_input: str, stream: bool, verbose: bool = False) -> Iterator[dict]:
        trace = self._start_trace(user_input)
        content = ""
        try:
            self._cancel_pending(trace)
            self.history.add_user(user_input)
            content = yield from self._run(trace, stream, verbose)
        finally:
            self._finish_trace(trace, content)

    def _resume(
        self, approval_id: str, approved: bool, stream: bool, verbose: bool = False
    ) -> Iterator[dict]:
        self._check_pending(approval_id)
        call = self._queue[0]
        decision = "approved" if approved else "rejected"
        trace = self._start_trace(f"[{decision} {call['name']}]")
        content = ""
        try:
            call["decision"] = decision
            self._pending_id = None
            if trace:
                trace.record_approval(call["name"], call["args"], decision)
            content = yield from self._run(trace, stream, verbose)
        finally:
            self._finish_trace(trace, content)

    def _run(self, trace: TurnTrace | None, stream: bool, verbose: bool) -> Iterator[dict]:
        """Drive the model/tool loop. Returns the final text (generator return)."""
        tool_schemas = self.tools.list_schemas() or None
        content = ""
        for _ in range(self.max_tool_rounds):
            if self._queue:
                paused = yield from self._drain_queue(trace, verbose)
                if paused:
                    return ""

            messages = self._build_context(trace)
            content, tool_calls = yield from self._generate(trace, messages, tool_schemas, stream)
            if not content.strip() and not tool_calls:
                # Nothing at all, typically a malformed tool call the server's parser
                # dropped. Ask once more; then say so rather than return silence.
                content, tool_calls = yield from self._generate(trace, messages, tool_schemas, stream)
                if not content.strip() and not tool_calls:
                    content = EMPTY_REPLY
                    if stream:
                        yield {"type": "token", "text": content}
            self.history.add_assistant(content, tool_calls)
            if verbose and content:
                print(f"  [assistant] {content}")

            if not tool_calls:
                yield {"type": "done", "reply": content}
                return content

            self._queue = [self._parse_tool_call(tc) for tc in tool_calls]

        # Round limit reached: still run the last requested tools, but don't
        # ask the model again.
        paused = yield from self._drain_queue(trace, verbose)
        if paused:
            return ""
        yield {"type": "done", "reply": content}
        return content

    def _generate(
        self,
        trace: TurnTrace | None,
        messages: list[dict],
        tool_schemas: list[dict] | None,
        stream: bool,
    ) -> Iterator[dict]:
        """One LLM call. Yields token events when streaming; returns (content, tool_calls)."""
        started = time.perf_counter()
        if not stream:
            response = self.client.chat(messages=messages, tools=tool_schemas)
            self._record_llm(trace, started, response, messages)
            message = response.get("message", response)
            return message.get("content") or "", list(message.get("tool_calls") or [])

        content, tool_calls, last_chunk = "", [], None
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
        return content, tool_calls

    def _drain_queue(self, trace: TurnTrace | None, verbose: bool) -> Iterator[dict]:
        """Run queued tool calls in order. Returns True if paused for approval."""
        while self._queue:
            call = self._queue[0]
            name, args = call["name"], call["args"]
            tool_def = self.tools.get(name)
            decision = call.get("decision")

            reason = None
            if decision is None:
                reason = approval_reason(
                    tool_def, self.history.messages, self.tools, self.injection_defense
                )
            if reason:
                call["reason"] = reason
                self._pending_id = uuid.uuid4().hex[:12]
                if trace:
                    trace.record_approval(name, args, "requested")
                if verbose:
                    print(f"  [approval needed] {name}({args})")
                yield {"type": "approval_required", **self.pending}
                return True

            self._queue.pop(0)
            if decision == "rejected":
                self.history.add_tool_result(REJECTED_RESULT)
                continue

            yield {"type": "tool", "name": name, "args": args}
            if verbose:
                print(f"  [tool call] {name}({args})")
            result = self._run_tool(trace, name, args)
            if verbose:
                print(f"  [tool result] {result}")
        return False

    def _check_pending(self, approval_id: str) -> None:
        if self._pending_id is None:
            raise ApprovalError("No tool call is waiting for approval.")
        if approval_id != self._pending_id:
            raise ApprovalError(f"Approval {approval_id!r} is not the pending one.")

    def _cancel_pending(self, trace: TurnTrace | None) -> None:
        """A new user message abandons any queued tool calls."""
        for call in self._queue:
            self.history.add_tool_result(CANCELLED_RESULT)
            if trace and self._pending_id:
                trace.record_approval(call["name"], call["args"], "cancelled")
        self.restore_pending(None)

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

    # ---- tools ------------------------------------------------------------

    @staticmethod
    def _parse_tool_call(tc: Any) -> dict[str, Any]:
        fn = tc.get("function", {})
        fn_args = fn.get("arguments") or {}
        if isinstance(fn_args, str):
            fn_args = json.loads(fn_args)
        return {"name": fn.get("name", ""), "args": dict(fn_args)}

    def _run_tool(self, trace: TurnTrace | None, name: str, args: dict) -> str:
        started = time.perf_counter()
        result = self.tools.call(name, args)
        if trace:
            trace.record_tool(name, args, result, time.perf_counter() - started)
        self.history.add_tool_result(self._mark_untrusted(trace, name, result))
        return result

    def _mark_untrusted(self, trace: TurnTrace | None, name: str, result: str) -> str:
        tool_def = self.tools.get(name)
        if not (self.injection_defense and tool_def and tool_def.untrusted_output):
            return result
        wrapped, flags = wrap_untrusted(name, result)
        if flags and trace:
            trace.record_injection(name, flags)
        return wrapped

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
