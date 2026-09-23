"""Ollama client wrapper — thin layer over the ollama-python SDK."""

from __future__ import annotations

import ollama


class OllamaClient:
    """Wraps the Ollama chat API with a stable interface so the rest of the
    codebase doesn't couple directly to the SDK."""

    def __init__(
        self,
        model: str = "qwen3:8b",
        base_url: str | None = None,
        think: bool = False,
    ):
        self.model = model
        # Qwen3 enables "thinking" by default, which adds several seconds of
        # hidden reasoning per call. Default it off for fast tool-style turns;
        # set think=True when deeper reasoning is worth the latency.
        self.think = think
        self._client = ollama.Client(host=base_url) if base_url else ollama.Client()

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
        kwargs: dict = {"model": self.model, "messages": messages, "think": self.think}
        if tools:
            kwargs["tools"] = tools
        response = self._client.chat(**kwargs)
        return response

    def chat_stream(self, messages: list[dict], tools: list[dict] | None = None):
        """Stream a chat response, yielding partial ChatResponse chunks.

        Each yielded chunk has a `.message` with incremental `content` and,
        on the final chunk(s), any `tool_calls`.
        """
        kwargs: dict = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "think": self.think,
        }
        if tools:
            kwargs["tools"] = tools
        yield from self._client.chat(**kwargs)
