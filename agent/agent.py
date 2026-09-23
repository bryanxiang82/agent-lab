"""Core agent loop — reason, act (tool call), observe, repeat."""

from __future__ import annotations

from .chat_history import ChatHistory
from .client import OllamaClient
from .tools import ToolRegistry, get_default_registry

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful AI assistant. "
    "When the user's question can be answered by calling a tool, "
    "use the appropriate tool. Otherwise answer directly."
)


class Agent:
    """A single-turn or multi-turn agent that talks to an LLM and can call tools.

    The main loop:
      1. Send the current chat history to the LLM.
      2. If the LLM returns tool_calls, execute them and feed results back.
      3. Repeat until the LLM produces a final text answer (no tool calls).
    """

    def __init__(
        self,
        model: str = "qwen3:8b",
        base_url: str | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        tool_registry: ToolRegistry | None = None,
        max_tool_rounds: int = 10,
        think: bool = False,
    ):
        self.client = OllamaClient(model=model, base_url=base_url, think=think)
        self.history = ChatHistory()
        self.tools = tool_registry or get_default_registry()
        self.max_tool_rounds = max_tool_rounds

        if system_prompt:
            self.history.add_system(system_prompt)

    # ---- public API -------------------------------------------------------

    def chat(self, user_input: str, verbose: bool = False) -> str:
        """Process one user turn and return the final assistant text."""
        self.history.add_user(user_input)

        tool_schemas = self.tools.list_schemas() or None

        for _ in range(self.max_tool_rounds):
            response = self.client.chat(
                messages=self.history.to_list(),
                tools=tool_schemas,
            )
            message = response.get("message", response)
            content = message.get("content", "") or ""
            tool_calls = message.get("tool_calls")

            self.history.add_assistant(content, tool_calls)

            if verbose and content:
                print(f"  [assistant] {content}")

            if not tool_calls:
                return content

            for tc in tool_calls:
                fn = tc.get("function", {})
                fn_name = fn.get("name", "")
                fn_args = fn.get("arguments", {})
                if isinstance(fn_args, str):
                    import json
                    fn_args = json.loads(fn_args)

                if verbose:
                    print(f"  [tool call] {fn_name}({fn_args})")

                result = self.tools.call(fn_name, fn_args)

                if verbose:
                    print(f"  [tool result] {result}")

                self.history.add_tool_result(result)

        return content

    def chat_stream(self, user_input: str):
        """Process one user turn as a generator of streaming events.

        Yields event dicts:
          - {"type": "token", "text": <delta>}  streamed answer text
          - {"type": "tool", "name": ..., "args": ...}  a tool was called
          - {"type": "done", "reply": <full text>}  final answer complete
        """
        import json

        self.history.add_user(user_input)
        tool_schemas = self.tools.list_schemas() or None

        content = ""
        for _ in range(self.max_tool_rounds):
            content = ""
            tool_calls: list = []

            for chunk in self.client.chat_stream(self.history.to_list(), tool_schemas):
                message = chunk.get("message", chunk)
                delta = message.get("content") or ""
                if delta:
                    content += delta
                    yield {"type": "token", "text": delta}
                if message.get("tool_calls"):
                    tool_calls.extend(message["tool_calls"])

            self.history.add_assistant(content, tool_calls)

            if not tool_calls:
                yield {"type": "done", "reply": content}
                return

            for tc in tool_calls:
                fn = tc.get("function", {})
                fn_name = fn.get("name", "")
                fn_args = fn.get("arguments", {})
                if isinstance(fn_args, str):
                    fn_args = json.loads(fn_args)

                yield {"type": "tool", "name": fn_name, "args": fn_args}

                result = self.tools.call(fn_name, fn_args)
                self.history.add_tool_result(result)

        yield {"type": "done", "reply": content}

    def reset(self) -> None:
        """Clear conversation history (keeps system prompt)."""
        system_msgs = [m for m in self.history.messages if m["role"] == "system"]
        self.history.clear()
        for m in system_msgs:
            self.history.messages.append(m)
