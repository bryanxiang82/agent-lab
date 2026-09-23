"""Interactive CLI for the LangGraph Planner + Executor multi-agent."""

from __future__ import annotations

import io
import sys

from langchain_core.messages import AIMessage, HumanMessage

from agent.graph import build_graph


def _ensure_utf8_stdout() -> None:
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout = io.TextIOWrapper(
            sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True,
        )
        sys.stderr = io.TextIOWrapper(
            sys.stderr.buffer, encoding="utf-8", errors="replace", line_buffering=True,
        )


def main() -> None:
    _ensure_utf8_stdout()
    print("=" * 60)
    print("  Agent Lab  —  LangGraph Planner + Executor")
    print("  Model: qwen3:8b via Ollama")
    print("  Commands:  /reset  /history  /quit")
    print("=" * 60)

    graph = build_graph()
    conversation_history: list = []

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
                conversation_history.clear()
                print("[conversation reset]")
                continue
            elif cmd == "/history":
                for i, msg in enumerate(conversation_history):
                    role = msg.__class__.__name__
                    content = getattr(msg, "content", "")
                    print(f"  [{i}] {role}: {content[:140]}")
                continue
            else:
                print(f"Unknown command: {user_input}")
                continue

        user_message = HumanMessage(content=user_input)
        conversation_history.append(user_message)

        initial_state = {
            "messages": list(conversation_history),
            "plan": [],
            "step_index": 0,
            "step_results": [],
            "final_answer": "",
        }

        print()
        result = graph.invoke(initial_state)

        for msg in result["messages"]:
            if isinstance(msg, AIMessage) and msg.content:
                content = msg.content
                if content.startswith("[Planner]") or content.startswith("[Executor]"):
                    print(f"  {content}")

        final = result.get("final_answer", "")
        if final:
            print(f"\nAssistant > {final}")
            conversation_history.append(AIMessage(content=final))


if __name__ == "__main__":
    main()
