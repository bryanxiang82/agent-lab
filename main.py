"""Interactive CLI for the Agent Lab agent."""

from __future__ import annotations

import agent.builtin_tools  # noqa: F401  — registers tools on import
from agent import Agent


def main() -> None:
    print("=" * 60)
    print("  Agent Lab  —  LLM Agent with Tool Calling")
    print("  Model: qwen3:8b via Ollama")
    print("  Commands:  /reset  /history  /tools  /quit")
    print("=" * 60)

    bot = Agent(model="qwen3:8b")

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
            elif cmd == "/tools":
                for schema in bot.tools.list_schemas():
                    fn = schema["function"]
                    params = ", ".join(fn["parameters"].get("required", []))
                    print(f"  {fn['name']}({params}) — {fn['description']}")
                continue
            else:
                print(f"Unknown command: {user_input}")
                continue

        reply = bot.chat(user_input, verbose=True)
        print(f"\nAssistant > {reply}")


if __name__ == "__main__":
    main()
