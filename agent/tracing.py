"""Per-turn tracing — records LLM calls, tool calls, tokens and latency."""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

_DEFAULT_TRACE_PATH = os.path.join("data", "traces.jsonl")
_RESULT_PREVIEW_CHARS = 200

logger = logging.getLogger("agent.trace")


def _tool_error(result: str) -> str | None:
    """ToolRegistry.call reports failures as a JSON {"error": ...} string."""
    try:
        parsed = json.loads(result)
    except (TypeError, ValueError):
        return None
    if isinstance(parsed, dict) and "error" in parsed:
        return str(parsed["error"])
    return None


@dataclass
class TurnTrace:
    session_id: str
    user_input: str
    started_at: str
    llm_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    reply: str = ""
    total_seconds: float = 0.0
    context_budget: int | None = None
    summarized: bool = False
    dropped_turns: int = 0
    approvals: list[dict[str, Any]] = field(default_factory=list)
    injection_flags: list[dict[str, Any]] = field(default_factory=list)
    _start: float = field(default_factory=time.perf_counter, repr=False)

    def record_llm(
        self,
        duration: float,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        estimated_tokens: int | None = None,
        messages_sent: int | None = None,
        kind: str = "chat",
    ) -> None:
        self.llm_calls.append({
            "kind": kind,
            "duration": round(duration, 3),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "estimated_tokens": estimated_tokens,
            "messages_sent": messages_sent,
        })

    def record_approval(self, name: str, args: dict, decision: str) -> None:
        """decision: requested, approved, rejected, or cancelled."""
        self.approvals.append({"name": name, "args": args, "decision": decision})

    def record_injection(self, tool: str, phrases: list[str]) -> None:
        """A tool result contained instruction-like text."""
        self.injection_flags.append({"tool": tool, "phrases": phrases})

    def record_context(self, stats: dict[str, Any]) -> None:
        self.context_budget = stats.get("budget")
        self.summarized = self.summarized or bool(stats.get("summarized"))
        self.dropped_turns += stats.get("dropped_turns", 0)

    def record_tool(self, name: str, args: dict, result: str, duration: float) -> None:
        self.tool_calls.append({
            "name": name,
            "args": args,
            "result": result[:_RESULT_PREVIEW_CHARS],
            "duration": round(duration, 3),
            "error": _tool_error(result),
        })

    @property
    def tool_names(self) -> list[str]:
        return [t["name"] for t in self.tool_calls]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("_start")
        return data


class Tracer:
    """Collects TurnTraces and appends each finished one to a JSON Lines file."""

    def __init__(self, path: str | None = _DEFAULT_TRACE_PATH):
        self.path = path
        if path:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def start_turn(self, session_id: str, user_input: str) -> TurnTrace:
        return TurnTrace(
            session_id=session_id,
            user_input=user_input,
            started_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )

    def finish(self, trace: TurnTrace, reply: str) -> TurnTrace:
        trace.reply = reply
        trace.total_seconds = round(time.perf_counter() - trace._start, 3)

        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(trace.to_dict(), ensure_ascii=False) + "\n")

        prompt_tokens = sum(c["prompt_tokens"] or 0 for c in trace.llm_calls)
        completion_tokens = sum(c["completion_tokens"] or 0 for c in trace.llm_calls)
        chat_calls = [c for c in trace.llm_calls if c["kind"] == "chat"]
        last_estimate = chat_calls[-1]["estimated_tokens"] if chat_calls else None
        ctx = f" ctx={last_estimate}/{trace.context_budget}" if last_estimate else ""
        if trace.summarized:
            ctx += " summarized"
        if trace.dropped_turns:
            ctx += f" dropped={trace.dropped_turns}"
        for approval in trace.approvals:
            ctx += f" approval={approval['name']}:{approval['decision']}"
        for flag in trace.injection_flags:
            ctx += f" injection_suspected={flag['tool']}"
        logger.info(
            "session=%s llm_calls=%d tools=%s tokens=%d/%d%s latency=%.1fs",
            trace.session_id,
            len(trace.llm_calls),
            trace.tool_names,
            prompt_tokens,
            completion_tokens,
            ctx,
            trace.total_seconds,
        )
        return trace
