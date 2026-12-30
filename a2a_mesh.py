"""Run the specialist agents as an A2A mesh (see agent/a2a_mesh.py).

    python a2a_mesh.py                     # http://127.0.0.1:8300/agents/<name>
    curl http://127.0.0.1:8300/agents/analyst/.well-known/agent-card.json

Any A2A client can call the agents; inside the mesh they call each other with
list_agents and ask_agent. agent-lab's main agent can join as a client by setting
AGENT_LAB_A2A_AGENTS=researcher=http://127.0.0.1:8300/agents/researcher,...
"""

from __future__ import annotations

import argparse
import logging

import uvicorn

import agent.builtin_tools  # noqa: F401 — registers the tools
from agent.a2a_mesh import build_mesh_app
from agent.mcp_client import MCPBridge
from agent.tools import get_default_registry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8300)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: [%(name)s] %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    with MCPBridge() as bridge:
        pool = get_default_registry().copy()
        for tool in bridge.tools:  # filesystem reading and the workspace writer
            pool.register(tool)
        app, directory = build_mesh_app(f"http://{args.host}:{args.port}", pool)
        for name, url in directory.items():
            print(f"  {name:10} {url}")
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
