"""GRPO (Group Relative Policy Optimization) with LoRA, rewarded by the task checks.

    finetune/.venv/Scripts/python finetune/train_grpo.py --iterations 40

Each iteration:
  1. For B questions, the current model answers each G times (sampled), as full
     agent episodes: tool calls are executed and fed back (rl_env.py).
  2. Each episode is scored by the same checks as the evaluation (tasks.check),
     with partial credit (rl_env.reward).
  3. Advantage = (reward - group mean) / group std: an answer is pushed up if it
     beat its siblings for the same question, down if it did worse. The group is
     the baseline, so unlike PPO there is no value model to train.
  4. Loss per generated token: -advantage * log p (one on-policy gradient step),
     plus beta * KL(policy || reference). The reference is the base model: the
     adapter switched off.

Groups where every answer scored the same teach nothing and are skipped: GRPO
can only reinforce behavior the model already produces sometimes.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import torch

from common import DEFAULT_MODEL, for_template, load_model
from rl_env import parse_turn, reward, run_tool
from tasks import Task, check, make_tasks

HERE = Path(__file__).resolve().parent


@dataclass
class Episode:
    task: Task
    messages: list[dict]
    turns: list[tuple[list[int], list[int]]] = field(default_factory=list)  # (prompt ids, generated ids)
    calls: list[dict] = field(default_factory=list)
    results: list[str] = field(default_factory=list)
    reply: str = ""
    done: bool = False
    score: dict = field(default_factory=dict)
    reward: float = 0.0
    advantage: float = 0.0


def app_prompt(teacher_path: Path) -> tuple[str, list[dict]]:
    """agent-lab's system prompt and tool schemas, from a recorded conversation."""
    row = json.loads(teacher_path.read_text(encoding="utf-8").splitlines()[0])
    return row["messages"][0]["content"], row["tools"]


@torch.no_grad()
def rollout(model, tokenizer, episodes: list[Episode], tools: list[dict], max_turns: int,
            max_new: int, temperature: float, chunk: int) -> None:
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    model.eval()
    for _ in range(max_turns):
        active = [e for e in episodes if not e.done]
        for i in range(0, len(active), chunk):
            batch = active[i:i + chunk]
            prompts = [tokenizer.apply_chat_template(for_template(e.messages), tools=tools, tokenize=False,
                                                     add_generation_prompt=True, enable_thinking=False)
                       for e in batch]
            enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            out = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=temperature,
                                 top_p=1.0, top_k=0, eos_token_id=im_end, pad_token_id=tokenizer.pad_token_id,
                                 use_cache=True)
            width = enc["input_ids"].shape[1]
            for row, e in enumerate(batch):
                gen = out[row, width:].tolist()
                gen = gen[:gen.index(im_end) + 1] if im_end in gen else gen  # keep the stop token
                prompt_ids = enc["input_ids"][row][enc["attention_mask"][row].bool()].tolist()
                e.turns.append((prompt_ids, gen))
                content, calls = parse_turn(tokenizer.decode(gen, skip_special_tokens=True))
                if calls and gen[-1] == im_end:
                    e.messages.append({"role": "assistant", "content": content, "tool_calls": [
                        {"function": {"name": c["name"], "arguments": c["args"]}} for c in calls]})
                    for c in calls:
                        result = run_tool(c["name"], c["args"])
                        e.calls.append(c)
                        e.results.append(result)
                        e.messages.append({"role": "tool", "content": result})
                else:
                    e.reply, e.done = content, True
                    e.messages.append({"role": "assistant", "content": content})
    for e in episodes:
        e.done = True
        e.score = check(e.task, e.calls, e.results, e.reply)
        e.reward = reward(e.score)


def token_logps(model, prompt: list[int], gen: list[int]) -> torch.Tensor:
    ids = torch.tensor([prompt + gen], device="cuda")
    logits = model(input_ids=ids).logits[0, len(prompt) - 1:-1].float()
    return torch.log_softmax(logits, -1).gather(1, torch.tensor(gen, device="cuda")[:, None]).squeeze(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--teacher", default=str(HERE / "data" / "teacher_train.jsonl"),
                        help="any recorded agent-lab conversation file, for the system prompt and tools")
    parser.add_argument("--out", default=str(HERE / "out" / "grpo"))
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--questions", type=int, default=8, help="B: questions per iteration")
    parser.add_argument("--group", type=int, default=8, help="G: answers per question")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--beta", type=float, default=0.04, help="KL penalty weight")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--r", type=int, default=16)
    parser.add_argument("--max-turns", type=int, default=3)
    parser.add_argument("--max-new", type=int, default=160)
    parser.add_argument("--chunk", type=int, default=16, help="episodes generated at once")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model, tokenizer = load_model(args.model, lora_r=args.r)
    tokenizer.padding_side = "left"
    system, tools = app_prompt(Path(args.teacher))
    pool = make_tasks("train", args.iterations * args.questions, seed=11)
    random.shuffle(pool)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    out = Path(args.out)
    history = []
    started = time.time()

    for it in range(1, args.iterations + 1):
        tasks = pool[(it - 1) * args.questions: it * args.questions]
        episodes = [Episode(t, [{"role": "system", "content": system}, {"role": "user", "content": t.question}])
                    for t in tasks for _ in range(args.group)]
        t0 = time.time()
        rollout(model, tokenizer, episodes, tools, args.max_turns, args.max_new, args.temperature, args.chunk)
        gen_s = time.time() - t0

        # Group-relative advantages.
        learn = []
        for g in range(0, len(episodes), args.group):
            group = episodes[g:g + args.group]
            rewards = torch.tensor([e.reward for e in group])
            if rewards.std() < 1e-6:
                continue  # all the same: nothing to compare
            for e, a in zip(group, ((rewards - rewards.mean()) / (rewards.std() + 1e-4)).tolist()):
                e.advantage = a
                learn.append(e)

        model.train()
        kl_sum, kl_tokens = 0.0, 0
        for e in learn:
            n_tokens = sum(len(gen) for _, gen in e.turns)
            for prompt, gen in e.turns:
                with torch.no_grad(), model.disable_adapter():
                    ref = token_logps(model, prompt, gen)
                pol = token_logps(model, prompt, gen)
                diff = ref - pol
                kl = torch.exp(diff) - diff - 1  # an unbiased, always-positive KL estimate (k3)
                # exp(pol - pol.detach()) is 1, but its gradient is grad(log p): the policy gradient.
                loss = (-(e.advantage * torch.exp(pol - pol.detach())) + args.beta * kl).sum()
                (loss / n_tokens / max(1, len(learn))).backward()
                kl_sum, kl_tokens = kl_sum + kl.sum().item(), kl_tokens + len(gen)
        if learn:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        by_kind = defaultdict(list)
        for e in episodes:
            by_kind[e.task.kind].append(e.score["pass"])
        entry = {"iteration": it, "reward": sum(e.reward for e in episodes) / len(episodes),
                 "pass": sum(e.score["pass"] for e in episodes) / len(episodes),
                 "groups_with_signal": len(learn) // args.group, "kl": kl_sum / max(1, kl_tokens),
                 "by_kind": {k: sum(v) / len(v) for k, v in sorted(by_kind.items())},
                 "generate_s": gen_s, "minutes": (time.time() - started) / 60}
        history.append(entry)
        kinds = " ".join(f"{k}={v:.0%}" for k, v in entry["by_kind"].items())
        print(f"it {it:3}: reward {entry['reward']:.2f} pass {entry['pass']:.0%} | {kinds} | "
              f"signal {entry['groups_with_signal']}/{args.questions} | kl {entry['kl']:.4f} | "
              f"{entry['minutes']:.1f} min", flush=True)
        if it % 10 == 0 or it == args.iterations:
            model.save_pretrained(out)
            (out / "train_history.json").write_text(json.dumps({"args": vars(args), "history": history},
                                                                indent=1), encoding="utf-8")
    print(f"saved adapter to {out}")


if __name__ == "__main__":
    main()
