"""Model registry: which models the agents can use, and how to reach them.

models.json (path from AGENT_LAB_MODELS_CONFIG) maps names to backends:

    {"models": {
        "qwen3:8b":          {"backend": "ollama"},
        "vllm/qwen3-1.7b":   {"backend": "openai", "model": "qwen3-1.7b",
                              "base_url": "http://localhost:8100/v1"}
    }}

backend "ollama" uses the Ollama API; "openai" any OpenAI-compatible server
(vLLM, llama.cpp, SGLang, a cloud API). A name that isn't listed is treated as
an Ollama model, so plain names like "qwen3:8b" keep working without the file.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from .client import DEFAULT_NUM_CTX, OllamaClient
from .openai_client import OpenAIClient

BACKENDS = ("ollama", "openai")


@dataclass
class ModelSpec:
    name: str
    backend: str = "ollama"
    model: str = ""  # the backend's own model id; defaults to name
    base_url: str | None = None
    api_key_env: str | None = None  # name of the environment variable holding the key
    num_ctx: int = DEFAULT_NUM_CTX
    description: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.backend not in BACKENDS:
            raise ValueError(f"model {self.name!r}: backend must be one of {BACKENDS}")
        if self.backend == "openai" and not self.base_url:
            raise ValueError(f"model {self.name!r}: an openai backend needs base_url")
        self.model = self.model or self.name

    @property
    def api_key(self) -> str:
        return os.environ.get(self.api_key_env, "") if self.api_key_env else ""

    def public(self) -> dict:
        """What the API shows: no keys or internal settings."""
        return {"name": self.name, "backend": self.backend, "model": self.model,
                "description": self.description}


class ModelRegistry:
    def __init__(self, specs: list[ModelSpec] = ()):
        self._specs = {s.name: s for s in specs}

    @classmethod
    def load(cls, path: str | Path | None) -> ModelRegistry:
        if not path or not Path(path).exists():
            return cls()
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([ModelSpec(name=name, **cfg) for name, cfg in data.get("models", {}).items()])

    def get(self, name: str) -> ModelSpec:
        return self._specs.get(name) or ModelSpec(name=name, backend="ollama")

    def names(self) -> list[str]:
        return list(self._specs)

    def specs(self) -> list[ModelSpec]:
        return list(self._specs.values())


def make_client(spec: ModelSpec, think: bool = False) -> OllamaClient | OpenAIClient:
    """A chat client for the hand-built Agent."""
    if spec.backend == "openai":
        return OpenAIClient(spec.model, spec.base_url, api_key=spec.api_key, think=think)
    return OllamaClient(model=spec.model, base_url=spec.base_url, think=think, num_ctx=spec.num_ctx)


def make_chat_model(spec: ModelSpec, think: bool = False):
    """A LangChain chat model for the LangGraph engines."""
    if spec.backend == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=spec.model, base_url=spec.base_url, api_key=spec.api_key or "none",
            extra_body={"chat_template_kwargs": {"enable_thinking": think}},
            http_client=httpx.Client(trust_env=False),
        )
    from langchain_ollama import ChatOllama

    kwargs = {"base_url": spec.base_url} if spec.base_url else {}
    return ChatOllama(model=spec.model, reasoning=think, num_ctx=spec.num_ctx, **kwargs)


def is_reachable(spec: ModelSpec, timeout: float = 2.0) -> bool:
    """Whether the model's server answers (not whether the model is loaded)."""
    if spec.backend == "openai":
        url = spec.base_url.rstrip("/") + "/models"
    else:
        host = spec.base_url or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
        url = (host if host.startswith("http") else f"http://{host}").rstrip("/") + "/api/tags"
    try:
        headers = {"Authorization": f"Bearer {spec.api_key}"} if spec.api_key else {}
        return httpx.get(url, timeout=timeout, headers=headers, trust_env=False).status_code == 200
    except httpx.HTTPError:
        return False
