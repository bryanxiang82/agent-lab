"""MCP client bridge — give the Agent tools from external MCP servers.

Servers are listed in mcp_servers.json, in the same shape Cursor uses, plus
optional keys:
  - "include_tools": allow-list of tool names to load
  - "approve_tools": tool names (or "all") that need user approval to run
  - "sensitive_tools": tool names that change state (approval tools count too);
    they need approval once untrusted content has been read
  - "trusted_tools": tool names whose results are not treated as untrusted
    (by default every MCP tool's output is untrusted)
  - "tool_notes": extra text appended to a tool's description
  - "cwd": working directory, relative to the project root

    {"mcpServers": {"filesystem": {
        "command": "node",
        "args": ["node_modules/@modelcontextprotocol/server-filesystem/dist/index.js", "."],
        "include_tools": ["list_directory", "read_text_file"]}}}

Each server runs as a subprocess for as long as the bridge is open. MCP is
async while the Agent loop is synchronous, so the connections live on a
background event loop (an anyio blocking portal) and every remote tool is
exposed as an ordinary blocking function inside a ToolDef. Tool names are
prefixed with the server name, e.g. "filesystem_read_text_file".
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import AbstractContextManager
from functools import partial
from pathlib import Path
from typing import Any

from anyio.from_thread import BlockingPortal, start_blocking_portal
from mcp import Client, StdioServerParameters

from .tools import ToolDef

logger = logging.getLogger("agent.mcp")

DEFAULT_CONFIG = "mcp_servers.json"
CALL_TIMEOUT_SECONDS = 60


def _result_text(result: Any) -> str:
    parts = [block.text for block in result.content if getattr(block, "text", None)]
    if not parts and result.structured_content is not None:
        return json.dumps(result.structured_content, ensure_ascii=False)
    return "\n".join(parts)


class MCPBridge:
    """Connects to the configured MCP servers and exposes their tools."""

    def __init__(
        self,
        config_path: str | Path | None = DEFAULT_CONFIG,
        cwd: str | Path | None = None,
    ):
        self.config_path = Path(config_path) if config_path else None
        self.cwd = str(cwd or Path.cwd())
        self.tools: list[ToolDef] = []
        self.servers: dict[str, list[str]] = {}
        self._portal_cm: AbstractContextManager[BlockingPortal] | None = None
        self._portal: BlockingPortal | None = None
        self._client_cms: list[AbstractContextManager[Any]] = []

    # ---- lifecycle --------------------------------------------------------

    def start(self) -> MCPBridge:
        if self.config_path is None or not self.config_path.exists():
            logger.info("No MCP config (%s); no MCP tools loaded", self.config_path)
            return self

        config = json.loads(self.config_path.read_text(encoding="utf-8"))
        self._portal_cm = start_blocking_portal()
        self._portal = self._portal_cm.__enter__()

        for name, spec in config.get("mcpServers", {}).items():
            try:
                self._connect(name, spec)
            except Exception as exc:  # noqa: BLE001 — one bad server must not stop the agent
                logger.warning("MCP server %r failed to start: %s", name, exc)
        return self

    def close(self) -> None:
        for cm in reversed(self._client_cms):
            try:
                cm.__exit__(None, None, None)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Error closing MCP server: %s", exc)
        self._client_cms.clear()
        if self._portal_cm is not None:
            self._portal_cm.__exit__(None, None, None)
            self._portal_cm = self._portal = None

    def __enter__(self) -> MCPBridge:
        return self.start()

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    # ---- internals --------------------------------------------------------

    def _connect(self, server: str, spec: dict[str, Any]) -> None:
        params = StdioServerParameters(
            command=spec["command"],
            args=spec.get("args", []),
            env={**os.environ, **spec.get("env", {})},
            cwd=str(Path(self.cwd) / spec["cwd"]) if "cwd" in spec else self.cwd,
        )
        client_cm = self._portal.wrap_async_context_manager(Client(params))
        client = client_cm.__enter__()
        self._client_cms.append(client_cm)

        include = spec.get("include_tools")
        approve = spec.get("approve_tools", [])
        sensitive = spec.get("sensitive_tools", [])
        trusted = spec.get("trusted_tools", [])
        notes = spec.get("tool_notes", {})
        listed = self._portal.call(client.list_tools).tools
        names = []
        for tool in listed:
            if include is not None and tool.name not in include:
                continue
            description = tool.description or tool.name
            if tool.name in notes:
                description = f"{description}\n{notes[tool.name]}"
            needs_approval = approve == "all" or tool.name in approve
            self.tools.append(ToolDef(
                name=f"{server}_{tool.name}",
                description=description,
                schema=tool.input_schema,
                func=partial(self._call, client, tool.name),
                requires_approval=needs_approval,
                untrusted_output=tool.name not in trusted,
                sensitive=needs_approval or tool.name in sensitive,
            ))
            names.append(tool.name)
        self.servers[server] = names
        logger.info("MCP server %r: %d tool(s) %s", server, len(names), names)

    def _call(self, client: Client, tool_name: str, **arguments: Any) -> str:
        try:
            result = self._portal.call(
                partial(client.call_tool, tool_name, arguments, CALL_TIMEOUT_SECONDS)
            )
        except Exception as exc:  # noqa: BLE001 — surfaces as a tool error to the model
            return json.dumps({"error": f"{type(exc).__name__}: {exc}"})
        text = _result_text(result)
        return json.dumps({"error": text}) if result.is_error else text
