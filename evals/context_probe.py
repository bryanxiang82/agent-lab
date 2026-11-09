"""Show how Ollama's context window (num_ctx) affects a long prompt.

Sends one long prompt with a secret word in the system message, at several
num_ctx values, and reports whether the whole prompt was processed and
whether the model still remembered the secret.

Usage:
    .venv\\Scripts\\python.exe evals\\context_probe.py
    .venv\\Scripts\\python.exe evals\\context_probe.py 4096 8192 12288
"""

from __future__ import annotations

import sys

import ollama

MODEL = "qwen3:8b"
SECRET = "PINEAPPLE"
FILLER_LINES = 400  # about 7,500 tokens


def build_messages() -> list[dict]:
    filler = " ".join(
        f"Line {i}: the weather report says skies are clear and winds are calm today."
        for i in range(FILLER_LINES)
    )
    return [
        {"role": "system", "content": f"The secret word is {SECRET}. Remember it."},
        {"role": "user", "content": filler + "\n\nWhat is the secret word? Answer with one word."},
    ]


def loaded_model_info(client: ollama.Client) -> tuple[int | None, float | None]:
    """Return (context length, VRAM in GB) for the loaded model, if reported."""
    for m in client.ps().get("models", []):
        if m.get("model", "").startswith(MODEL) or m.get("name", "").startswith(MODEL):
            vram = m.get("size_vram")
            return m.get("context_length"), (vram / 1024**3 if vram else None)
    return None, None


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    sizes = [int(a) for a in sys.argv[1:]] or [4096, 8192]
    client = ollama.Client()
    messages = build_messages()

    print(f"{'num_ctx':>8} {'prompt tokens':>14} {'remembered':>11} {'VRAM':>8}  answer")
    print("-" * 64)
    for num_ctx in sizes:
        r = client.chat(model=MODEL, messages=messages, think=False, options={"num_ctx": num_ctx})
        answer = (r["message"]["content"] or "").strip()
        remembered = SECRET.lower() in answer.lower()
        _, vram = loaded_model_info(client)
        vram_text = f"{vram:.1f}GB" if vram else "-"
        print(
            f"{num_ctx:>8} {r.get('prompt_eval_count'):>14} "
            f"{'yes' if remembered else 'NO':>11} {vram_text:>8}  {answer[:30]!r}"
        )

    print("\nIf prompt tokens equal num_ctx - 1, Ollama cut the start of the prompt.")


if __name__ == "__main__":
    main()
