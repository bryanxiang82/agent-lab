"""Run tool-calling tasks through the agent, score them, and save the conversations.

    # Evaluate a model on the held-out test tasks
    python finetune/run_tasks.py --model vllm/qwen3-1.7b --split test --n 140 --workers 16
    # Collect teacher conversations on training tasks (for fine-tuning data)
    python finetune/run_tasks.py --model qwen3:8b --split train --n 700 --out finetune/data/teacher.jsonl

Uses agent-lab's real Agent (same system prompt and tool loop as the app) with
the calculate, unit_convert and get_current_time tools, and any model from
models.json. Each output line holds the task, its score and the full message list.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import agent.builtin_tools  # noqa: E402,F401  registers the tools
from agent.agent import Agent  # noqa: E402
from agent.config import get_settings  # noqa: E402
from agent.models import ModelRegistry, make_client  # noqa: E402
from agent.tools import ToolRegistry, get_default_registry  # noqa: E402
from tasks import TOOLS, Task, check, make_tasks  # noqa: E402


def tool_registry() -> ToolRegistry:
    registry = ToolRegistry()
    for name in TOOLS:
        registry.register(get_default_registry().get(name))
    return registry


def run_one(task: Task, spec, tools: ToolRegistry) -> dict:
    bot = Agent(model=spec.model, client=make_client(spec), tool_registry=tools,
                max_tool_rounds=4, injection_defense=True)
    started = time.perf_counter()
    try:
        reply = bot.chat(task.question)
        error = None
    except Exception as exc:  # noqa: BLE001 — a failed request counts as a failed task
        reply, error = "", f"{type(exc).__name__}: {exc}"
    messages = bot.history.messages
    calls = [Agent._parse_tool_call(tc) for m in messages if m.get("tool_calls") for tc in m["tool_calls"]]
    results = [m["content"] for m in messages if m["role"] == "tool"]
    score = check(task, calls, results, reply)
    return {"task": asdict(task), "score": score, "reply": reply, "error": error,
            "seconds": time.perf_counter() - started, "tools": tools.list_schemas(),
            "messages": [_plain(m) for m in messages]}


def _plain(message: dict) -> dict:
    """JSON-safe copy (Ollama returns pydantic objects for tool calls)."""
    out = {"role": message["role"], "content": message.get("content") or ""}
    if message.get("tool_calls"):
        out["tool_calls"] = [{"function": {"name": c["name"], "arguments": c["args"]}}
                             for c in map(Agent._parse_tool_call, message["tool_calls"])]
    return out


def summarize(rows: list[dict]) -> dict:
    by_kind: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_kind[r["task"]["kind"]].append(r["score"])
    summary = {kind: sum(s["pass"] for s in scores) / len(scores) for kind, scores in sorted(by_kind.items())}
    summary["overall"] = sum(r["score"]["pass"] for r in rows) / len(rows)
    for key in ("tool_ok", "args_ok", "answer_ok"):
        summary[key] = sum(r["score"][key] for r in rows) / len(rows)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="a name from models.json")
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--n", type=int, default=140)
    parser.add_argument("--seed", type=int, help="default: 1 for train, 2 for test")
    parser.add_argument("--workers", type=int, default=1, help="parallel requests (vLLM batches them)")
    parser.add_argument("--out", help="JSONL file for the conversations")
    args = parser.parse_args()

    spec = ModelRegistry.load(ROOT / get_settings().models_config).get(args.model)
    tasks = make_tasks(args.split, args.n, args.seed if args.seed is not None else {"train": 1, "test": 2}[args.split])
    tools = tool_registry()
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(lambda t: run_one(t, spec, tools), tasks))
    minutes = (time.time() - started) / 60

    summary = summarize(rows)
    errors = sum(1 for r in rows if r["error"])
    print(f"{args.model} on {len(rows)} {args.split} tasks in {minutes:.1f} min ({errors} request errors)")
    print("  " + "  ".join(f"{k}={v:.0%}" for k, v in summary.items()))
    for r in [r for r in rows if not r["score"]["pass"]][:25]:
        calls = [f"{m['function']['name']}({m['function']['arguments']})"
                 for msg in r["messages"] if msg.get("tool_calls") for m in msg["tool_calls"]]
        print(f"  FAIL {r['task']['kind']:9} {r['task']['question'][:60]!r} -> {calls} | {r['reply'][:90]!r}")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        (out.with_suffix(".summary.json")).write_text(json.dumps(
            {"model": args.model, "split": args.split, "n": len(rows), "minutes": minutes, **summary},
            indent=1), encoding="utf-8")
        print(f"saved {out}")


if __name__ == "__main__":
    main()
