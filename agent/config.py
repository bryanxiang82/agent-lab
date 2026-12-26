"""Settings for the API server, from environment variables or a .env file.

Every setting can be set as AGENT_LAB_<NAME>, e.g. AGENT_LAB_API_KEYS. The
Ollama address comes from Ollama's own OLLAMA_HOST variable, which the ollama
and LangChain clients read directly (useful inside Docker).
"""

from __future__ import annotations

import os
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AGENT_LAB_", env_file=".env", extra="ignore")

    # Default model name; models.json lists the others and how to reach them.
    model: str = "qwen3:8b"
    models_config: str = "models.json"

    # Named API keys: "alice:key1,bob:key2". Each name gets its own sessions.
    # With no keys, the server only accepts requests from this machine.
    api_keys: str = ""

    rate_limit_per_minute: int = 30
    max_message_chars: int = 8000
    # Web pages allowed to call the API from a browser (comma-separated).
    cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501"

    db_path: str = os.path.join("data", "memory.db")
    mcp_config: str = "mcp_servers.json"
    log_level: str = "INFO"

    @property
    def principals(self) -> dict[str, str]:
        """API key -> user name."""
        result: dict[str, str] = {}
        for entry in self.api_keys.split(","):
            entry = entry.strip()
            if not entry:
                continue
            name, sep, key = entry.partition(":")
            if not sep or not name.strip() or not key.strip():
                raise ValueError("AGENT_LAB_API_KEYS entries must look like name:key")
            result[key.strip()] = name.strip()
        return result

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
