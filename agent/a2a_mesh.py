"""The specialist agents as an A2A mesh: separate agents that ask each other.

Each specialist (researcher, analyst, writer) is served as its own A2A agent at
<base>/agents/<name>, with its own tools plus list_agents / ask_agent. Unlike
multi_agent.py, where only the supervisor delegates, any agent here can ask any
other: the analyst can ask the researcher for a number it needs, the writer can
ask the analyst to compute what goes in the file.
"""

from __future__ import annotations

from typing import Any, Callable

import httpx
from fastapi import FastAPI
from starlette.routing import Mount

from .a2a import AgentSpec, a2a_routes, peer_tools
from .agent import Agent
from .multi_agent import DEFAULT_SPECIALISTS, Specialist
from .tools import ToolRegistry

PEER_PROMPT = (
    "You work with other agents and ask them with ask_agent. Only do what your own tools "
    "can do. For any part of a task that needs a skill you don't have, such as a "
    "calculation when you have no calculator, ask the agent whose skill matches instead "
    "of working it out yourself, then use its answer. That includes content you are asked "
    "to write: get facts and results from the right agent first. The other agents are:"
)

SKILLS = {  # A2A 1.0 requires tags on every skill
    "researcher": [{"id": "research", "name": "Research", "tags": ["search", "documents", "web"],
                    "description": "finds facts in the knowledge base, project files and the web",
                    "examples": ["Which embedding model does Agent Lab use?"]}],
    "analyst": [{"id": "calculate", "name": "Calculate", "tags": ["math", "units"],
                 "description": "calculations and unit conversions",
                 "examples": ["What is 17.5% of 2480?", "Convert 30 C to F"]}],
    "writer": [{"id": "write_file", "name": "Write a file", "tags": ["files", "workspace"],
                "description": "writes a file to the workspace folder (needs human approval)",
                "examples": ["Save a note named notes.txt containing ..."]}],
}


def build_mesh_app(
    base_url: str,
    pool: ToolRegistry,
    make_agent: Callable[..., Any] | None = None,
    specialists: list[Specialist] | None = None,
    http_factory: Callable[[], httpx.AsyncClient] | None = None,
) -> tuple[FastAPI, dict[str, str]]:
    """The mesh as one FastAPI app; returns (app, directory of name -> A2A URL).

    make_agent(name, system_prompt, tools) builds an agent (default: an Ollama Agent).
    """
    specialists = specialists or DEFAULT_SPECIALISTS
    directory = {s.name: f"{base_url.rstrip('/')}/agents/{s.name}" for s in specialists}
    make_agent = make_agent or (lambda name, prompt, tools: Agent(system_prompt=prompt, tool_registry=tools,
                                                                    session_id=f"a2a-{name}"))
    app = FastAPI(title="Agent Lab A2A mesh")

    def roster(self_name: str) -> str:
        # In the prompt, so the model knows its peers without calling list_agents first.
        return " ".join(
            f"{s.name} ({'; '.join(k['description'] for k in SKILLS.get(s.name, [])) or s.description})."
            for s in specialists if s.name != self_name)

    for spec in specialists:
        tools = ToolRegistry()
        for name in spec.tools:
            if pool.get(name):
                tools.register(pool.get(name))
        for tool in peer_tools(spec.name, directory, http_factory):
            tools.register(tool)
        prompt = f"{spec.prompt} {PEER_PROMPT} {roster(spec.name)}"
        card_spec = AgentSpec(spec.name, spec.description, SKILLS.get(spec.name, []))
        # The JSON-RPC endpoint is the mount's root: advertise it with the slash
        # (a POST to the bare path would be redirected, and clients don't follow that).
        routes = a2a_routes(card_spec, directory[spec.name] + "/",
                            lambda n=spec.name, p=prompt, t=tools: make_agent(n, p, t))
        app.router.routes.append(Mount(f"/agents/{spec.name}", routes=routes))

    @app.get("/agents")
    def list_mesh_agents():
        """The agents in this mesh and their A2A URLs."""
        return directory

    return app, directory
