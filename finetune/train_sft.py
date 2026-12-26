"""Supervised fine-tuning (SFT) with LoRA on the teacher's verified conversations.

    finetune/.venv/Scripts/python finetune/train_sft.py --data finetune/data/teacher_train.jsonl

Each assistant turn is one sample: the prompt exactly as vLLM renders it, and the
assistant's tokens as the target. The loss covers only the target, so the model
learns to produce tool calls and answers, not to predict system prompts or tool output.
Saves a PEFT adapter that vLLM can load (--enable-lora).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

from common import DEFAULT_MODEL, encode_pair, load_model, load_rows, turn_pair

HERE = Path(__file__).resolve().parent


def build_samples(tokenizer, rows: list[dict], max_len: int) -> list[dict]:
    samples = []
    for row in rows:
        for i, m in enumerate(row["messages"]):
            if m["role"] == "assistant":
                pair = encode_pair(tokenizer, *turn_pair(tokenizer, row["messages"], row["tools"], i), max_len)
                if pair:
                    samples.append(pair)
    return samples


def sample_loss(model, sample: dict) -> torch.Tensor:
    ids = torch.tensor([sample["prompt"] + sample["target"]], device="cuda")
    labels = torch.tensor([[-100] * len(sample["prompt"]) + sample["target"]], device="cuda")
    return model(input_ids=ids, labels=labels).loss


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--data", default=str(HERE / "data" / "teacher_train.jsonl"))
    parser.add_argument("--out", default=str(HERE / "out" / "sft"))
    parser.add_argument("--r", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--accum", type=int, default=8, help="samples per optimizer step")
    parser.add_argument("--max-len", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model, tokenizer = load_model(args.model, lora_r=args.r)
    rows = load_rows(args.data)
    samples = build_samples(tokenizer, rows, args.max_len)
    random.shuffle(samples)
    val, train = samples[:40], samples[40:]
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"{len(rows)} conversations -> {len(train)} train / {len(val)} val samples; "
          f"training {trainable / 1e6:.1f}M of {total / 1e6:.0f}M parameters ({trainable / total:.2%})")

    @torch.no_grad()
    def val_loss() -> float:
        model.eval()
        loss = sum(sample_loss(model, s).item() for s in val) / len(val)
        model.train()
        return loss

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps = math.ceil(len(train) * args.epochs / args.accum)
    history = [{"step": 0, "val_loss": val_loss()}]
    print(f"step 0: val loss {history[0]['val_loss']:.4f}")
    model.train()
    started, step = time.time(), 0
    order = [s for _ in range(args.epochs) for s in random.sample(train, len(train))]
    for i, sample in enumerate(order):
        (sample_loss(model, sample) / args.accum).backward()
        if (i + 1) % args.accum == 0 or i + 1 == len(order):
            step += 1
            lr = args.lr * min(1.0, step / 10) * 0.5 * (1 + math.cos(math.pi * step / steps))
            for group in optimizer.param_groups:
                group["lr"] = lr
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if step % 25 == 0 or step == steps:
                history.append({"step": step, "val_loss": val_loss(), "minutes": (time.time() - started) / 60})
                print(f"step {step}/{steps}: val loss {history[-1]['val_loss']:.4f} "
                      f"({history[-1]['minutes']:.1f} min, peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB)")

    out = Path(args.out)
    model.save_pretrained(out)
    (out / "train_history.json").write_text(json.dumps(
        {"args": vars(args), "samples": len(train), "history": history}, indent=1), encoding="utf-8")
    print(f"saved adapter to {out} in {(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
