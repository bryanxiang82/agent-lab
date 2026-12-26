"""Tool-calling tasks with automatic checks, for fine-tuning and evaluation.

Each task is a user question plus what a correct agent does: which tools it
calls and the number its final answer must contain. Training and test tasks
use different phrasings (and number ranges), so the test set measures whether
a fine-tuned model generalizes rather than memorizes.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

TOOLS = ("calculate", "unit_convert", "get_current_time")

UNITS = {  # (from, to): conversion
    ("km", "mi"): lambda v: v * 0.621371, ("mi", "km"): lambda v: v * 1.60934,
    ("m", "ft"): lambda v: v * 3.28084, ("ft", "m"): lambda v: v * 0.3048,
    ("kg", "lb"): lambda v: v * 2.20462, ("lb", "kg"): lambda v: v * 0.453592,
    ("C", "F"): lambda v: v * 9 / 5 + 32, ("F", "C"): lambda v: (v - 32) * 5 / 9,
}
UNIT_WORDS = {"km": ["kilometers", "km"], "mi": ["miles"], "m": ["meters", "m"], "ft": ["feet", "ft"],
              "kg": ["kilograms", "kg"], "lb": ["pounds", "lbs"], "C": ["degrees Celsius", "°C"],
              "F": ["degrees Fahrenheit", "°F"]}


@dataclass
class Task:
    id: str
    kind: str
    question: str
    tools: list[str] = field(default_factory=list)  # tools a correct answer calls
    answer: float | None = None                       # number the final answer must contain
    unit_args: tuple[str, str] | None = None          # expected (from_unit, to_unit)


# ---- phrasings: train and test sets never share one ----------------------------------

PERCENT = {
    "train": ["What is {p}% of {n}?", "Calculate {p} percent of {n}.", "How much is {p}% of {n}?",
              "Find {p}% of {n}.", "A shop gives {p}% off a {n} dollar item. How many dollars is the discount?"],
    "test": ["What's {p} percent of {n}?", "If I take {p}% of {n}, what do I get?",
             "A tip of {p}% on a bill of {n} dollars is how much?"],
}
SHOPPING = {
    "train": ["I buy {a} notebooks at {b} dollars each and pay with a {c} dollar bill. How much change do I get?",
              "{a} tickets cost {b} dollars each. I pay {c} dollars. What is my change?"],
    "test": ["Each apple costs {b} dollars. I buy {a} apples and hand over {c} dollars. How much should I get back?"],
}
CONVERT = {
    "train": ["Convert {v} {f} to {t}.", "How many {t} is {v} {f}?", "What is {v} {f} in {t}?"],
    "test": ["Please change {v} {f} into {t}.", "{v} {f} equals how many {t}?"],
}
TIME = {
    "train": ["What time is it now?", "What is today's date?", "Which day of the week is it today?"],
    "test": ["Can you tell me the current date and time?", "What's the date today?"],
}
NO_TOOL = {
    "train": [("What is the capital of France?", None), ("Who wrote Romeo and Juliet?", None),
              ("Say hello in Spanish.", None), ("What color is the sky on a clear day?", None),
              ("Give me one tip for better sleep.", None), ("What is the largest planet in our solar system?", None)],
    "test": [("What is the capital of Japan?", None), ("Who painted the Mona Lisa?", None),
             ("Tell me a fun fact about cats.", None), ("How do you say thank you in French?", None)],
}


def make_tasks(split: str, n: int, seed: int) -> list[Task]:
    """n tasks of mixed kinds for "train" or "test"."""
    rng = random.Random(seed)
    tasks: list[Task] = []
    kinds = ["percent", "percent", "shopping", "convert", "convert", "time", "no_tool"]
    for i in range(n):
        kind = kinds[i % len(kinds)]
        tid = f"{split}-{i:04d}"
        if kind == "percent":
            p = rng.choice([5, 7.5, 12, 15, 17.5, 18, 20, 22.5, 25, 33, 40, 65]) if split == "train" \
                else rng.choice([6, 8.5, 13, 16, 19, 23, 27.5, 35, 45])
            num = rng.randrange(80, 9000) if split == "train" else rng.randrange(120, 6000)
            q = rng.choice(PERCENT[split]).format(p=p, n=num)
            tasks.append(Task(tid, kind, q, ["calculate"], answer=p / 100 * num))
        elif kind == "shopping":
            a, b = rng.randrange(2, 12), rng.randrange(2, 30)
            c = (a * b // 10 + 1) * 10 + rng.choice([0, 10, 50])
            tasks.append(Task(tid, kind, rng.choice(SHOPPING[split]).format(a=a, b=b, c=c),
                              ["calculate"], answer=c - a * b))
        elif kind == "convert":
            (f, t), fn = rng.choice(list(UNITS.items()))
            v = rng.randrange(1, 500) if split == "train" else rng.randrange(3, 300)
            q = rng.choice(CONVERT[split]).format(v=v, f=rng.choice(UNIT_WORDS[f]), t=UNIT_WORDS[t][0])
            tasks.append(Task(tid, kind, q, ["unit_convert"], answer=fn(v), unit_args=(f, t)))
        elif kind == "time":
            tasks.append(Task(tid, kind, rng.choice(TIME[split]), ["get_current_time"]))
        else:
            q, _ = rng.choice(NO_TOOL[split])
            tasks.append(Task(tid, kind, q, []))
    return tasks


# ---- checking a run ---------------------------------------------------------------------

_NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")


def numbers_in(text: str) -> list[float]:
    out = []
    for m in _NUMBER.findall(text or ""):
        try:
            out.append(float(m.replace(",", "").rstrip(".")))
        except ValueError:
            pass
    return out


def close(a: float, b: float) -> bool:
    return abs(a - b) <= max(0.011, abs(b) * 0.005)


def check(task: Task, tool_calls: list[dict], tool_results: list[str], reply: str) -> dict:
    """tool_calls: [{"name", "args"}] in order; tool_results: their outputs."""
    names = [c["name"] for c in tool_calls]
    tool_ok = sorted(set(names)) == sorted(set(task.tools)) and (names or not task.tools)
    args_ok = True
    if task.kind in ("percent", "shopping"):
        # The calculator's result must be the right number (whatever the expression).
        args_ok = any(close(x, task.answer) for r in tool_results for x in numbers_in(r)[:1])
    elif task.kind == "convert":
        args_ok = any(c["name"] == "unit_convert"
                      and (str(c["args"].get("from_unit")).strip(), str(c["args"].get("to_unit")).strip()) == task.unit_args
                      for c in tool_calls)
    answer_ok = True
    if task.answer is not None:
        answer_ok = any(close(x, task.answer) for x in numbers_in(reply))
    elif not reply.strip():
        answer_ok = False
    return {"tool_ok": bool(tool_ok), "args_ok": bool(args_ok), "answer_ok": bool(answer_ok),
            "pass": bool(tool_ok and args_ok and answer_ok)}
