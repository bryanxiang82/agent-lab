"""Direct Preference Optimization (DPO) with LoRA.

    finetune/.venv/Scripts/python finetune/train_dpo.py

Pairs: for training tasks the base model got wrong, the prompt is the system
prompt and question; "chosen" is the teacher's verified first assistant turn,
"rejected" is the base model's actual first turn (answering without a tool,
an expression the calculator can't parse, a wrong unit name, ...).

DPO raises the likelihood of chosen over rejected, measured relative to a frozen
reference model, so the policy can't drift far from what it already knows:

    loss = -log sigmoid(beta * [(log p(chosen) - log p_ref(chosen))
                                - (log p(rejected) - log p_ref(rejected))])

The reference is the base model: the same weights with the LoRA adapter disabled,
so it costs no extra memory. RLHF reaches the same goal with a separate reward
model and reinforcement learning (PPO); DPO gets there with a classification-like loss.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from common import DEFAULT_MODEL, encode_pair, load_model, load_rows, turn_pair

HERE = Path(__file__).resolve().parent


def first_assistant(messages: list[dict]) -> int:
    return next(i for i, m in enumerate(messages) if m["role"] == "assistant")


def encode_triple(tokenizer, prompt: str, chosen: str, rejected: str, kind: str, max_len: int) -> dict | None:
    c = encode_pair(tokenizer, prompt, chosen, max_len)
    r = encode_pair(tokenizer, prompt, rejected, max_len)
    if not (c and r) or chosen == rejected:
        return None
    return {"prompt": c["prompt"], "chosen": c["target"], "rejected": r["target"], "kind": kind}


def replaced(messages: list[dict], index: int, message: dict) -> list[dict]:
    return messages[:index] + [message] + messages[index + 1:]


def make_pairs(tokenizer, teacher_path: Path, base_path: Path, max_len: int, balanced: bool) -> list[dict]:
    """Pairs from the base model's real first-turn mistakes; with balanced, also
    pairs teaching when *not* to call a tool, so DPO can't learn "always call one"."""
    teacher = {r["task"]["id"]: r for r in load_rows(teacher_path)}
    pairs = []
    for row in load_rows(base_path, passing_only=False):
        good = teacher.get(row["task"]["id"])
        if row["score"]["pass"] or good is None:
            continue
        t_i, b_i = first_assistant(good["messages"]), first_assistant(row["messages"])
        prompt, chosen = turn_pair(tokenizer, good["messages"], good["tools"], t_i)
        b_prompt, rejected = turn_pair(tokenizer, row["messages"], row["tools"], b_i)
        if b_prompt != prompt:
            continue  # the mistake came later in the conversation: prompts differ
        if p := encode_triple(tokenizer, prompt, chosen, rejected, row["task"]["kind"], max_len):
            pairs.append(p)
    if not balanced:
        return pairs

    rng = random.Random(0)
    extra = []
    for good in teacher.values():
        msgs, tools = good["messages"], good["tools"]
        turns = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
        if not good["task"]["tools"]:
            # No tool needed: answering beats calling one.
            fake = {"role": "assistant", "content": "", "tool_calls": [{"function": {
                "name": rng.choice(["get_current_time", "calculate"]),
                "arguments": {} if rng.random() < 0.5 else {"expression": "1 + 1"}}}]}
            prompt, chosen = turn_pair(tokenizer, msgs, tools, turns[0])
            _, rejected = turn_pair(tokenizer, replaced(msgs, turns[0], fake), tools, turns[0])
            kind = "no_tool"
        elif len(turns) >= 2 and msgs[turns[-2]].get("tool_calls"):
            # After the tool result: answering beats calling the tool again.
            last = turns[-1]
            repeat = {"role": "assistant", "content": "", "tool_calls": msgs[turns[-2]]["tool_calls"]}
            prompt, chosen = turn_pair(tokenizer, msgs, tools, last)
            _, rejected = turn_pair(tokenizer, replaced(msgs, last, repeat), tools, last)
            kind = "answer_after_tool"
        else:
            continue
        if p := encode_triple(tokenizer, prompt, chosen, rejected, kind, max_len):
            extra.append(p)
    rng.shuffle(extra)
    return pairs + extra[:len(pairs)]


def sequence_logp(model, prompt: list[int], target: list[int]) -> torch.Tensor:
    """Sum of log-probabilities of the target tokens given the prompt."""
    ids = torch.tensor([prompt + target], device="cuda")
    logits = model(input_ids=ids).logits[0, len(prompt) - 1:-1].float()  # predictions for target tokens
    return torch.log_softmax(logits, -1).gather(1, torch.tensor(target, device="cuda")[:, None]).sum()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--teacher", default=str(HERE / "data" / "teacher_train.jsonl"))
    parser.add_argument("--base-runs", default=str(HERE / "data" / "base_train.jsonl"))
    parser.add_argument("--out", default=str(HERE / "out" / "dpo"))
    parser.add_argument("--r", type=int, default=16)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--accum", type=int, default=8)
    parser.add_argument("--max-len", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--balanced", action="store_true",
                        help="add pairs for no-tool questions and for answering after a tool result")
    parser.add_argument("--sft-weight", type=float, default=0.0,
                        help="add this times the chosen answers' language-model loss (DPO + NLL, 'RPO')")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model, tokenizer = load_model(args.model, lora_r=args.r)
    pairs = make_pairs(tokenizer, Path(args.teacher), Path(args.base_runs), args.max_len, args.balanced)
    kinds = {}
    for p in pairs:
        kinds[p["kind"]] = kinds.get(p["kind"], 0) + 1
    print(f"{len(pairs)} preference pairs: {kinds}")

    # Reference log-probabilities never change: compute them once, adapter off.
    started = time.time()
    model.eval()
    with torch.no_grad(), model.disable_adapter():
        for p in pairs:
            p["ref_chosen"] = sequence_logp(model, p["prompt"], p["chosen"]).item()
            p["ref_rejected"] = sequence_logp(model, p["prompt"], p["rejected"]).item()
    print(f"reference log-probs in {(time.time() - started) / 60:.1f} min")

    params = [q for q in model.parameters() if q.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    order = [p for _ in range(args.epochs) for p in random.sample(pairs, len(pairs))]
    steps = math.ceil(len(order) / args.accum)
    model.train()
    history, window, step = [], [], 0
    for i, p in enumerate(order):
        policy_chosen = sequence_logp(model, p["prompt"], p["chosen"])
        chosen = policy_chosen - p["ref_chosen"]
        rejected = sequence_logp(model, p["prompt"], p["rejected"]) - p["ref_rejected"]
        margin = args.beta * (chosen - rejected)
        loss = -F.logsigmoid(margin)
        if args.sft_weight:
            # DPO only cares about the gap; without this it can make both answers
            # less likely, e.g. lower the probability of every text answer.
            loss = loss - args.sft_weight * policy_chosen / len(p["chosen"])
        (loss / args.accum).backward()
        window.append((loss.item(), margin.item()))
        if (i + 1) % args.accum == 0 or i + 1 == len(order):
            step += 1
            lr = args.lr * min(1.0, step / 5) * 0.5 * (1 + math.cos(math.pi * step / steps))
            for group in optimizer.param_groups:
                group["lr"] = lr
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if step % 10 == 0 or step == steps:
                losses, margins = zip(*window)
                entry = {"step": step, "loss": sum(losses) / len(losses),
                         "reward_margin": sum(margins) / len(margins),
                         "accuracy": sum(m > 0 for m in margins) / len(margins),
                         "minutes": (time.time() - started) / 60}
                history.append(entry)
                window = []
                print(f"step {step}/{steps}: loss {entry['loss']:.3f}, reward margin {entry['reward_margin']:.2f}, "
                      f"chosen preferred {entry['accuracy']:.0%} ({entry['minutes']:.1f} min)")

    out = Path(args.out)
    model.save_pretrained(out)
    (out / "train_history.json").write_text(json.dumps(
        {"args": vars(args), "pairs": len(pairs), "kinds": kinds, "history": history}, indent=1), encoding="utf-8")
    print(f"saved adapter to {out}")


if __name__ == "__main__":
    main()
