"""Load-test an OpenAI-compatible chat endpoint (vLLM, Ollama's /v1, ...).

    python serving/load_test.py --base-url http://localhost:8100/v1 --model qwen3-1.7b --label vllm
    python serving/load_test.py --base-url http://localhost:11434/v1 --model qwen3:1.7b --label ollama

For each concurrency level, keeps that many streaming requests in flight until
--rounds x concurrency requests have finished, and reports:

    TTFT          time to first token: how long a user waits before text appears
    latency       time until the whole answer has arrived
    tok/s/req     generation speed one user sees (after the first token)
    total tok/s   tokens generated per second across all requests: server throughput

Results are also written to serving/results/<label>.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

import httpx

PROMPT = ("Write a long, detailed story about a lighthouse keeper who finds a message in a bottle. "
          "Describe the setting, the characters and every event. /no_think")


def percentile(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    k = (len(ordered) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


async def one_request(client: httpx.AsyncClient, url: str, body: dict) -> dict:
    start = time.perf_counter()
    first = None
    chunks = 0
    usage_tokens = None
    async with client.stream("POST", url, json=body) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            data = json.loads(payload)
            if data.get("usage"):
                usage_tokens = data["usage"].get("completion_tokens")
            for choice in data.get("choices") or []:
                delta = choice.get("delta") or {}
                # Thinking models may stream reasoning separately (Ollama: "reasoning");
                # those are generated tokens too.
                if delta.get("content") or delta.get("reasoning") or delta.get("reasoning_content"):
                    first = first or time.perf_counter()
                    chunks += 1
    end = time.perf_counter()
    tokens = usage_tokens or chunks  # servers stream about one token per chunk
    decode = (tokens - 1) / (end - first) if first and end > first and tokens > 1 else float("nan")
    return {"ttft": (first or end) - start, "latency": end - start, "tokens": tokens, "decode_tps": decode}


async def run_level(base_url: str, model: str, concurrency: int, total: int, max_tokens: int,
                    extra: dict) -> dict:
    url = base_url.rstrip("/") + "/chat/completions"
    body = {"model": model, "messages": [{"role": "user", "content": PROMPT}], "stream": True,
            "max_tokens": max_tokens, "temperature": 0.7,
            "stream_options": {"include_usage": True}, **extra}
    limits = httpx.Limits(max_connections=concurrency + 4)
    async with httpx.AsyncClient(timeout=httpx.Timeout(600.0), trust_env=False, limits=limits) as client:
        semaphore = asyncio.Semaphore(concurrency)
        errors = 0

        async def guarded():
            nonlocal errors
            async with semaphore:
                try:
                    return await one_request(client, url, body)
                except httpx.HTTPError:
                    errors += 1
                    return None

        started = time.perf_counter()
        results = [r for r in await asyncio.gather(*(guarded() for _ in range(total))) if r]
        wall = time.perf_counter() - started

    ttft = [r["ttft"] for r in results]
    latency = [r["latency"] for r in results]
    decode = [r["decode_tps"] for r in results if r["decode_tps"] == r["decode_tps"]]
    tokens = sum(r["tokens"] for r in results)
    return {
        "concurrency": concurrency, "requests": len(results), "errors": errors, "wall_s": wall,
        "ttft_p50": percentile(ttft, 0.5), "ttft_p95": percentile(ttft, 0.95),
        "latency_p50": percentile(latency, 0.5), "latency_p95": percentile(latency, 0.95),
        "decode_tps_mean": statistics.mean(decode) if decode else float("nan"),
        "avg_tokens": tokens / max(1, len(results)), "total_tps": tokens / wall,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--label", required=True, help="name for the report, e.g. vllm or ollama")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    parser.add_argument("--rounds", type=int, default=2, help="requests per level = rounds x concurrency")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--vllm", action="store_true",
                        help="send vLLM options: no thinking, and ignore end-of-text so every answer "
                             "has exactly --max-tokens tokens")
    args = parser.parse_args()

    extra = {"chat_template_kwargs": {"enable_thinking": False}, "ignore_eos": True} if args.vllm else {}
    asyncio.run(run_level(args.base_url, args.model, 1, 1, 16, extra))  # warm-up: load the model

    print(f"{args.label}: {args.model} at {args.base_url}, up to {args.max_tokens} tokens per answer\n")
    print(f"{'conc':>4} | {'TTFT p50':>8} | {'TTFT p95':>8} | {'latency p50':>11} | {'latency p95':>11} | "
          f"{'tok/s/req':>9} | {'total tok/s':>11} | {'tokens':>6} | errors")
    levels = []
    for c in args.concurrency:
        r = asyncio.run(run_level(args.base_url, args.model, c, c * args.rounds, args.max_tokens, extra))
        levels.append(r)
        print(f"{c:>4} | {r['ttft_p50']:>7.2f}s | {r['ttft_p95']:>7.2f}s | {r['latency_p50']:>10.1f}s | "
              f"{r['latency_p95']:>10.1f}s | {r['decode_tps_mean']:>9.1f} | {r['total_tps']:>11.1f} | "
              f"{r['avg_tokens']:>6.0f} | {r['errors']}")

    out = Path(__file__).resolve().parent / "results" / f"{args.label}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"label": args.label, "model": args.model, "base_url": args.base_url,
                               "max_tokens": args.max_tokens, "levels": levels}, indent=1), encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
