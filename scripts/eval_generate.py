import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_prompts(path: Path) -> list[str]:
    prompts = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        prompts.append(text)
    return prompts


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate samples from a trained checkpoint.")
    parser.add_argument("--model", default="checkpoints/yn_base", help="Model folder.")
    parser.add_argument("--prompts", default="eval_prompts.txt", help="Text file with one prompt per line.")
    parser.add_argument("--max-new-tokens", type=int, default=256, help="Max tokens to generate per prompt.")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature.")
    parser.add_argument("--top-p", type=float, default=0.9, help="Top-p sampling.")
    args = parser.parse_args()

    prompts_path = Path(args.prompts)
    if not prompts_path.exists():
        raise SystemExit(f"Missing prompts file: {prompts_path}")

    prompts = load_prompts(prompts_path)
    if not prompts:
        raise SystemExit(f"No prompts found in {prompts_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(args.model)
    model.to(device)
    model.eval()

    for idx, prompt in enumerate(prompts, 1):
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
            )
        text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        print(f"--- Prompt {idx} ---")
        print(prompt)
        print("--- Output ---")
        print(text)
        print()


if __name__ == "__main__":
    main()
