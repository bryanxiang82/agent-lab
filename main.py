"""Interactive CLI for the Agent Lab agent."""

from __future__ import annotations

import argparse
import io
import logging
import sys

import agent.builtin_tools  # noqa: F401  — registers tools on import
from agent import Agent
from agent.builtin_tools import get_rag_store
from agent.config import get_settings
from agent.lg_agent import LangGraphAgent
from agent.models import ModelRegistry, make_client
from agent.multi_agent import MultiAgent
from agent.mcp_client import MCPBridge
from agent.memory import MemoryStore
from agent.tracing import Tracer


def _ensure_utf8_stdout() -> None:
    """Force UTF-8 output on Windows to avoid GBK encoding errors with emoji."""
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout = io.TextIOWrapper(
            sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True,
        )
        sys.stderr = io.TextIOWrapper(
            sys.stderr.buffer, encoding="utf-8", errors="replace", line_buffering=True,
        )


def main() -> None:
    _ensure_utf8_stdout()
    parser = argparse.ArgumentParser(description="Agent Lab CLI")
    parser.add_argument(
        "--engine", choices=["hand", "langgraph", "multi"], default="hand",
        help="hand: hand-written agent loop; langgraph: the same agent on LangGraph; "
        "multi: a supervisor delegating to specialist agents",
    )
    parser.add_argument(
        "--model", default=get_settings().model,
        help="a model name from models.json (default: AGENT_LAB_MODEL or qwen3:8b)",
    )
    args = parser.parse_args()
    spec = ModelRegistry.load(get_settings().models_config).get(args.model)

    logging.basicConfig(level=logging.INFO, format="  [trace] %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    print("=" * 60)
    print("  Agent Lab  —  LLM Agent with Tool Calling")
    print(f"  Model: {spec.name} ({spec.backend})  |  Engine: {args.engine}")
    print("  Commands:  /reset  /history  /facts  /tools  /graph  /ingest  /rag_status  /quit")
    print("=" * 60)

    engine = {"hand": Agent, "langgraph": LangGraphAgent, "multi": MultiAgent}[args.engine]
    model_args = ({"client": make_client(spec)} if args.engine == "hand" else {"model_spec": spec})
    with MCPBridge() as mcp_bridge:
        bot = engine(
            model=spec.model,
            memory=MemoryStore(),
            extra_tools=mcp_bridge.tools,
            tracer=Tracer(),
            session_id="cli",
            **model_args,
        )
        _chat_loop(bot)


def _chat_loop(bot: Agent | LangGraphAgent) -> None:
    while True:
        try:
            user_input = input("\nYou > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue

        if user_input.startswith("/"):
            cmd = user_input.lower()
            if cmd == "/quit":
                print("Bye!")
                break
            elif cmd == "/reset":
                bot.reset()
                print("[conversation reset]")
                continue
            elif cmd == "/history":
                for i, msg in enumerate(bot.history.to_list()):
                    role = msg["role"]
                    content = msg.get("content", "")
                    tcs = msg.get("tool_calls")
                    print(f"  [{i}] {role}: {content[:120]}")
                    if tcs:
                        for tc in tcs:
                            fn = tc.get("function", {})
                            print(f"       -> tool_call: {fn.get('name')}({fn.get('arguments')})")
                continue
            elif cmd == "/facts":
                facts = bot.facts()
                for fact in facts:
                    print(f"  - {fact}")
                if not facts:
                    print("  (no facts saved yet)")
                continue
            elif cmd == "/graph":
                if isinstance(bot, MultiAgent):
                    print(bot.describe())
                elif isinstance(bot, LangGraphAgent):
                    print(bot.mermaid())
                else:
                    print("  /graph is available with --engine langgraph or multi")
                continue
            elif cmd == "/tools":
                for schema in bot.tools.list_schemas():
                    fn = schema["function"]
                    params = ", ".join(fn["parameters"].get("required", []))
                    print(f"  {fn['name']}({params}) — {fn['description']}")
                continue
            elif cmd == "/ingest":
                store = get_rag_store()
                print("  Ingesting documents from docs/ ...")
                try:
                    s = store.ingest(verbose=True)
                    print(
                        f"  Done: {s['files']} file(s), {s['chunks']} chunk(s) "
                        f"({s['added']} added, {s['updated']} updated, {s['removed']} removed)."
                    )
                except (FileNotFoundError, ValueError) as exc:
                    print(f"  Error: {exc}")
                continue
            elif cmd == "/rag_status":
                store = get_rag_store()
                print(store.status())
                continue
            else:
                print(f"Unknown command: {user_input}")
                continue

        reply = bot.chat(user_input, verbose=True)
        while bot.pending:
            pending = bot.pending
            print(f"\n  The agent wants to run {pending['name']} with {pending['args']}")
            if pending.get("reason"):
                print(f"  ({pending['reason']})")
            try:
                answer = input("  Allow it? [y/N] > ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                answer = "n"
            reply = bot.resolve(pending["id"], approved=answer in ("y", "yes"), verbose=True)
        print(f"\nAssistant > {reply}")


if __name__ == "__main__":
    main()
