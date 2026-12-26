"""Shared by the training scripts: loading the model and turning conversations
into (prompt, target) token pairs exactly as the model sees them at inference."""

from __future__ import annotations

import json
import os
from pathlib import Path

# A local copy (e.g. the one vLLM serves, through \\wsl.localhost\...) or a Hugging Face id.
DEFAULT_MODEL = os.environ.get("FINETUNE_BASE_MODEL", "Qwen/Qwen3-1.7B")
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_rows(path: str | Path, passing_only: bool = True) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if r["score"]["pass"]] if passing_only else rows


def for_template(messages: list[dict]) -> list[dict]:
    """agent-lab history -> the shape Qwen's chat template expects."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [{"type": "function", "function": tc["function"]} for tc in m["tool_calls"]]
        out.append(m)
    return out


def turn_pair(tokenizer, messages: list[dict], tools: list[dict], index: int) -> tuple[str, str]:
    """(prompt, target) text for the assistant message at `index`.

    prompt: the conversation before it plus the generation prompt, which is
    what vLLM sends the model (with thinking off, an empty <think></think>);
    target: what the model must generate, up to and including <|im_end|>.
    """
    msgs = for_template(messages)
    kwargs = dict(tools=tools, tokenize=False, enable_thinking=False)
    prompt = tokenizer.apply_chat_template(msgs[:index], add_generation_prompt=True, **kwargs)
    full = tokenizer.apply_chat_template(msgs[:index + 1], **kwargs)
    if not full.startswith(prompt):
        raise ValueError("chat template renders history differently from the generation prompt")
    target = full[len(prompt):]
    end = target.index("<|im_end|>") + len("<|im_end|>")
    return prompt, target[:end]


def encode_pair(tokenizer, prompt: str, target: str, max_len: int) -> dict | None:
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    target_ids = tokenizer(target, add_special_tokens=False)["input_ids"]
    if len(prompt_ids) + len(target_ids) > max_len:
        return None
    return {"prompt": prompt_ids, "target": target_ids}


def load_model(path: str, lora_r: int | None = None, alpha: int | None = None, dropout: float = 0.05):
    """Base model in bf16 on the GPU, optionally wrapped with a new LoRA adapter."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path)
    # use_kernels=False: don't swap in optimized kernels downloaded from the Hugging Face Hub.
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, use_kernels=False).to("cuda")
    model.config.use_cache = False
    # Recompute activations in the backward pass instead of storing them: slower,
    # but the 1.7B model then trains in 8 GB.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    if lora_r:
        config = LoraConfig(r=lora_r, lora_alpha=alpha or 2 * lora_r, lora_dropout=dropout,
                            target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
        model = get_peft_model(model, config)
    return model, tokenizer
