"""Ollama client wrapper — thin layer over the ollama-python SDK."""

from __future__ import annotations

import ollama

DEFAULT_NUM_CTX = 8192


class OllamaClient:
    """Wraps the Ollama chat API with a stable interface so the rest of the
    codebase doesn't couple directly to the SDK."""

    def __init__(
        self,
        model: str = "qwen3:8b",
        base_url: str | None = None,
        think: bool = False,
        num_ctx: int = DEFAULT_NUM_CTX,
    ):
        self.model = model
        # Qwen3 enables "thinking" by default, which adds several seconds of
        # hidden reasoning per call. Default it off for fast tool-style turns;
        # set think=True when deeper reasoning is worth the latency.
        self.think = think
        # Ollama otherwise runs the model with a 4096-token window and silently
        # drops the start of longer prompts (including the system prompt).
        # 8192 fits qwen3:8b plus its KV cache in 8 GB of VRAM.
        self.num_ctx = num_ctx
        self._client = ollama.Client(host=base_url) if base_url else ollama.Client()

    def _request(self, messages: list[dict], tools: list[dict] | None, **extra) -> dict:
        kwargs: dict = {
            "model": self.model,
            "messages": messages,
            "think": self.think,
            "options": {"num_ctx": self.num_ctx},
            **extra,
        }
        if tools:
            kwargs["tools"] = tools
        return kwargs

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        """Send a chat request and return the raw response dict.

        Parameters
        ----------
        messages : list[dict]
            OpenAI-compatible message list
            (role / content / tool_calls / tool_call_id).
        tools : list[dict] | None
            Tool definitions in the Ollama/OpenAI function-calling schema.
        """
        return self._client.chat(**self._request(messages, tools))

    def chat_stream(self, messages: list[dict], tools: list[dict] | None = None):
        """Stream a chat response, yielding partial ChatResponse chunks.

        Each yielded chunk has a `.message` with incremental `content` and,
        on the final chunk(s), any `tool_calls`.
        """
        yield from self._client.chat(**self._request(messages, tools, stream=True))
