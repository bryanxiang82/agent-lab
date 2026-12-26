"""The fine-tuning task generator and its scoring (finetune/tasks.py)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "finetune"))

from tasks import PERCENT, Task, check, make_tasks, numbers_in  # noqa: E402


def test_train_and_test_never_share_a_phrasing():
    train = {t.question for t in make_tasks("train", 300, seed=1)}
    test = make_tasks("test", 140, seed=2)
    assert not train & {t.question for t in test}
    for template in PERCENT["test"]:
        assert template not in PERCENT["train"]


def test_tasks_are_reproducible_and_mixed():
    a, b = make_tasks("train", 70, seed=1), make_tasks("train", 70, seed=1)
    assert [t.question for t in a] == [t.question for t in b]
    assert {t.kind for t in a} == {"percent", "shopping", "convert", "time", "no_tool"}


def test_numbers_in_handles_commas_and_trailing_dots():
    assert numbers_in("It is 1,234.5 dollars. Or 7.") == [1234.5, 7.0]


def call(name, **args):
    return {"name": name, "args": args}


def test_percent_needs_the_calculator_and_the_right_number():
    task = Task("t", "percent", "What is 17.5% of 2480?", ["calculate"], answer=434.0)

    good = check(task, [call("calculate", expression="17.5/100*2480")], ["434.0"], "It is 434.")
    assert good["pass"]

    wrong_math = check(task, [call("calculate", expression="17.5*2480")], ["43400.0"], "It is 43400.")
    assert wrong_math["tool_ok"] and not wrong_math["args_ok"] and not wrong_math["pass"]

    no_tool = check(task, [], [], "17.5% of 2480 is 434.")
    assert no_tool["answer_ok"] and not no_tool["tool_ok"] and not no_tool["pass"]


def test_conversion_checks_unit_names():
    task = Task("t", "convert", "Convert 10 kg to pounds.", ["unit_convert"], answer=22.0462, unit_args=("kg", "lb"))
    good = check(task, [call("unit_convert", value=10, from_unit="kg", to_unit="lb")],
                 ["10 kg = 22.0462 lb"], "10 kg is 22.05 lb.")
    assert good["pass"]
    bad_unit = check(task, [call("unit_convert", value=10, from_unit="kg", to_unit="lbs")],
                     ["Unsupported conversion"], "Sorry.")
    assert not bad_unit["args_ok"] and not bad_unit["pass"]


def test_no_tool_questions_fail_if_a_tool_is_called():
    task = Task("t", "no_tool", "What is the capital of France?", [])
    assert check(task, [], [], "Paris.")["pass"]
    assert not check(task, [call("get_current_time")], ["2026-12-26"], "Paris.")["pass"]
    assert not check(task, [], [], "")["pass"]
