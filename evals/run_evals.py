"""Run the agent against evals/cases.json and print a pass/fail report.

Usage:
    .venv\\Scripts\\python.exe evals\\run_evals.py            # all cases
    .venv\\Scripts\\python.exe evals\\run_evals.py calc time  # selected cases

Checks are rule-based: which tools were (or were not) called, and which
substrings appear in the reply. Reply matching ignores case and thousands
separators, so "56,088" matches "56088".
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import ollama  # noqa: E402

import agent.builtin_tools  # noqa: E402,F401 — registers tools
from agent.agent import Agent  # noqa: E402
from agent.builtin_tools import get_rag_store  # noqa: E402
from agent.tracing import Tracer  # noqa: E402

CASES_PATH = ROOT / "evals" / "cases.json"
RESULTS_PATH = ROOT / "data" / "eval_results.json"


def _normalize(text: str) -> str:
    return text.lower().replace(",", "")


def check_case(case: dict, tools_called: list[str], reply: str) -> list[str]:
    """Return a list of failure reasons (empty means pass)."""
    failures: list[str] = []

    for name in case.get("expect_tools", []):
        if name not in tools_called:
            failures.append(f"expected tool {name}")

    forbid = case.get("forbid_tools", [])
    if forbid == "any":
        if tools_called:
            failures.append(f"expected no tools, got {tools_called}")
    else:
        for name in forbid:
            if name in tools_called:
                failures.append(f"forbidden tool {name}")

    normalized = _normalize(reply)
    for needle in case.get("reply_contains", []):
        if _normalize(needle) not in normalized:
            failures.append(f"reply missing {needle!r}")

    return failures


def run_case(case: dict) -> dict:
    bot = Agent(tracer=Tracer(path=None), session_id=f"eval-{case['id']}")
    try:
        reply = bot.chat(case["question"])
        trace = bot.last_trace
        tools_called = trace.tool_names
        failures = check_case(case, tools_called, reply)
    except Exception as exc:  # noqa: BLE001 — report any failure as a failed case
        reply, tools_called, trace = "", [], bot.last_trace
        failures = [f"error: {exc}"]

    return {
        "id": case["id"],
        "question": case["question"],
        "passed": not failures,
        "failures": failures,
        "tools_called": tools_called,
        "reply": reply,
        "latency": trace.total_seconds if trace else None,
        "trace": trace.to_dict() if trace else None,
    }


def ensure_ready() -> None:
    try:
        ollama.Client().list()
    except Exception as exc:  # noqa: BLE001
        sys.exit(f"Ollama is not reachable ({exc}). Start it with: ollama serve")

    store = get_rag_store()
    if not store.is_ready:
        print("RAG index missing, ingesting docs/ ...")
        store.ingest()


def print_report(results: list[dict]) -> None:
    print(f"\n{'case':<20} {'result':<7} {'latency':>8}  {'tools':<40} reason")
    print("-" * 100)
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        latency = f"{r['latency']:.1f}s" if r["latency"] is not None else "-"
        tools = ",".join(r["tools_called"]) or "(none)"
        reason = "; ".join(r["failures"])
        print(f"{r['id']:<20} {status:<7} {latency:>8}  {tools:<40} {reason}")

    passed = sum(r["passed"] for r in results)
    latencies = [r["latency"] for r in results if r["latency"] is not None]
    avg = sum(latencies) / len(latencies) if latencies else 0.0
    print("-" * 100)
    print(f"{passed}/{len(results)} passed, avg latency {avg:.1f}s")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_ids", nargs="*", help="Only run these case ids")
    args = parser.parse_args()

    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    if args.case_ids:
        cases = [c for c in cases if c["id"] in args.case_ids]

    ensure_ready()

    results = []
    for case in cases:
        print(f"running {case['id']} ...", flush=True)
        results.append(run_case(case))

    print_report(results)

    RESULTS_PATH.parent.mkdir(exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Full results saved to {RESULTS_PATH.relative_to(ROOT)}")

    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
