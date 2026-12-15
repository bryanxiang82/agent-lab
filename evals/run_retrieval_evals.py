"""Measure retrieval quality: does search find the passage that answers the question?

Usage:
    .venv\\Scripts\\python.exe evals\\run_retrieval_evals.py              # all modes
    .venv\\Scripts\\python.exe evals\\run_retrieval_evals.py --no-rerank  # skip the slow LLM mode

Each case names the source file(s) and a phrase the right chunk contains. A
retrieved chunk counts as a hit if it comes from one of those sources and
contains the phrase (ignoring case and backticks). For each retrieval mode:

  hit@1  the first result is a hit
  hit@4  a hit is among the first 4 results (what the agent actually sees)
  MRR    mean of 1/rank of the first hit within the top 10 (0 if none)

Modes: vector, bm25, hybrid (both, fused), +translate (hybrid, plus an English
translation of non-English queries), +tr+rerank (also LLM re-ranking).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from agent.rag import RAGStore, make_llm_reranker, make_llm_translator  # noqa: E402

CASES_PATH = ROOT / "evals" / "retrieval_cases.json"
RESULTS_PATH = ROOT / "data" / "retrieval_results.json"
DEPTH = 10


def _norm(text: str) -> str:
    return text.lower().replace("`", "")


def is_hit(chunk: dict, case: dict) -> bool:
    sources = case["source"] if isinstance(case["source"], list) else [case["source"]]
    return chunk["source"] in sources and _norm(case["text"]) in _norm(chunk["content"])


def first_hit_rank(chunks: list[dict], case: dict) -> int | None:
    for rank, chunk in enumerate(chunks, start=1):
        if is_hit(chunk, case):
            return rank
    return None


def check_cases_answerable(store: RAGStore, cases: list[dict]) -> list[str]:
    """Every case must have at least one matching chunk, or the case is broken."""
    return [c["id"] for c in cases if not any(is_hit(ch, c) for ch in store.chunks.values())]


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-rerank", action="store_true", help="Skip the LLM re-ranking mode")
    args = parser.parse_args()

    store = RAGStore()
    if not store.load():
        print("No index found, ingesting docs/ ...")
        store.ingest()
    store.ingest()  # pick up any changed files

    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    broken = check_cases_answerable(store, cases)
    if broken:
        sys.exit(f"These cases have no matching chunk in the index: {broken}")

    translator = make_llm_translator()
    modes = {
        "vector": dict(mode="vector", rerank=False, translate=False),
        "bm25": dict(mode="bm25", rerank=False, translate=False),
        "hybrid": dict(mode="hybrid", rerank=False, translate=False),
        "+translate": dict(mode="hybrid", rerank=False, translate=True),
    }
    if not args.no_rerank:
        store.reranker = make_llm_reranker()
        modes["+tr+rerank"] = dict(mode="hybrid", rerank=True, translate=True)

    ranks: dict[str, dict[str, int | None]] = {m: {} for m in modes}
    seconds: dict[str, float] = {}
    for name, opts in modes.items():
        store.rewriter = translator if opts["translate"] else None
        started = time.perf_counter()
        for case in cases:
            hits = store.retrieve(case["question"], k=DEPTH, mode=opts["mode"], rerank=opts["rerank"])
            ranks[name][case["id"]] = first_hit_rank(hits, case)
        seconds[name] = (time.perf_counter() - started) / len(cases)

    col = 14
    print(f"\n{'case':<18}" + "".join(f"{m:>{col}}" for m in modes))
    print("-" * (18 + col * len(modes)))
    for case in cases:
        cells = "".join(f"{(ranks[m][case['id']] or '-'):>{col}}" for m in modes)
        print(f"{case['id']:<18}{cells}")
    print("-" * (18 + col * len(modes)))

    summary = {}
    for name in modes:
        found = list(ranks[name].values())
        summary[name] = {
            "hit@1": sum(r == 1 for r in found) / len(found),
            "hit@4": sum(r is not None and r <= 4 for r in found) / len(found),
            "mrr": sum(1 / r for r in found if r) / len(found),
            "seconds_per_query": round(seconds[name], 3),
        }
    for metric in ("hit@1", "hit@4", "mrr"):
        print(f"{metric:<18}" + "".join(f"{summary[m][metric]:>{col}.2f}" for m in modes))
    print(f"{'sec/query':<18}" + "".join(f"{summary[m]['seconds_per_query']:>{col}.2f}" for m in modes))
    print(f"\nRanks show where the first correct passage appeared (- = not in top {DEPTH}).")

    RESULTS_PATH.parent.mkdir(exist_ok=True)
    RESULTS_PATH.write_text(
        json.dumps({"summary": summary, "ranks": ranks}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved to {RESULTS_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
