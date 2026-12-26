"""Client for OpenAI-compatible chat servers (vLLM, llama.cpp server, SGLang, ...).

Same interface as OllamaClient, so the agent loop doesn't change. The two APIs
differ in how tool calls are represented, which this class translates:

    agent history (Ollama style)           OpenAI style
    assistant tool_calls:                  assistant tool_calls:
      {"function": {name, arguments: {}}}    {"id", "type": "function",
                                              "function": {name, arguments: "<json>"}}
    tool result: {"role": "tool",          tool result: {"role": "tool",
                  "content"}                             "tool_call_id", "content"}

Responses are returned in Ollama's shape ({"message": ..., "prompt_eval_count",
"eval_count"}) with tool-call arguments parsed into dicts.
"""

from __future__ import annotations

import json
from typing import Any, Iterator

import httpx

TIMEOUT = httpx.Timeout(120.0, connect=5.0)


def to_openai_messages(messages: list[dict]) -> list[dict]:
    """Give tool calls ids and link each tool result to its call, in order."""
    out: list[dict] = []
    pending_ids: list[str] = []
    n = 0
    for msg in messages:
        role = msg["role"]
        if role == "assistant" and msg.get("tool_calls"):
            calls = []
            for tc in msg["tool_calls"]:
                fn = tc.get("function", {})
                args = fn.get("arguments") or {}
                n += 1
                call_id = tc.get("id") or f"call_{n}"
                calls.append({"id": call_id, "type": "function", "function": {
                    "name": fn.get("name", ""),
                    "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False),
                }})
            pending_ids = [c["id"] for c in calls]
            out.append({"role": "assistant", "content": msg.get("content") or None, "tool_calls": calls})
        elif role == "tool":
            if pending_ids:
                out.append({"role": "tool", "tool_call_id": pending_ids.pop(0), "content": msg.get("content", "")})
            else:
                # Its call was trimmed from the context; OpenAI servers reject an
                # unanswered-to tool message, so keep the content as plain text.
                out.append({"role": "user", "content": f"[tool result]\n{msg.get('content', '')}"})
        else:
            out.append({"role": role, "content": msg.get("content", "")})
    return out


def _parse_args(raw: str) -> dict:
    try:
        value = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        return {"_raw": raw}
    return value if isinstance(value, dict) else {"value": value}


class OpenAIClient:
    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str = "",
        think: bool = False,
        max_tokens: int | None = None,
        http: httpx.Client | None = None,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.think = think
        self.max_tokens = max_tokens
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        # trust_env=False: local servers must not go through a corporate proxy.
        self._http = http or httpx.Client(timeout=TIMEOUT, headers=headers, trust_env=False)

    def _body(self, messages: list[dict], tools: list[dict] | None, stream: bool) -> dict:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": to_openai_messages(messages),
            "stream": stream,
            # Qwen3 thinks before answering unless told not to (as with Ollama's think=False).
            "chat_template_kwargs": {"enable_thinking": self.think},
        }
        if tools:
            body["tools"] = tools
        if self.max_tokens:
            body["max_tokens"] = self.max_tokens
        if stream:
            body["stream_options"] = {"include_usage": True}
        return body

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        response = self._http.post(f"{self.base_url}/chat/completions", json=self._body(messages, tools, False))
        response.raise_for_status()
        data = response.json()
        message = data["choices"][0]["message"]
        result: dict[str, Any] = {"role": "assistant", "content": message.get("content") or ""}
        if message.get("tool_calls"):
            result["tool_calls"] = [
                {"function": {"name": tc["function"]["name"], "arguments": _parse_args(tc["function"].get("arguments", ""))}}
                for tc in message["tool_calls"]
            ]
        usage = data.get("usage") or {}
        return {"message": result, "done": True,
                "prompt_eval_count": usage.get("prompt_tokens"), "eval_count": usage.get("completion_tokens")}

    def chat_stream(self, messages: list[dict], tools: list[dict] | None = None) -> Iterator[dict]:
        """Yield text deltas as they arrive; tool calls (streamed in pieces) and
        token counts come in one final chunk."""
        calls: dict[int, dict] = {}
        usage: dict = {}
        body = self._body(messages, tools, True)
        with self._http.stream("POST", f"{self.base_url}/chat/completions", json=body) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                chunk = json.loads(payload)
                usage = chunk.get("usage") or usage
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if delta.get("content"):
                        yield {"message": {"role": "assistant", "content": delta["content"]}, "done": False}
                    for tc in delta.get("tool_calls") or []:
                        call = calls.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                        fn = tc.get("function") or {}
                        call["name"] += fn.get("name") or ""
                        call["arguments"] += fn.get("arguments") or ""
        final: dict[str, Any] = {"role": "assistant", "content": ""}
        if calls:
            final["tool_calls"] = [
                {"function": {"name": c["name"], "arguments": _parse_args(c["arguments"])}}
                for _, c in sorted(calls.items())
            ]
        yield {"message": final, "done": True,
               "prompt_eval_count": usage.get("prompt_tokens"), "eval_count": usage.get("completion_tokens")}
