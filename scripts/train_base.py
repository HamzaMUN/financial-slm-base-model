import argparse
import json
from multiprocessing import cpu_count
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import (
    DataCollatorForLanguageModeling,
    LlamaConfig,
    LlamaForCausalLM,
    LlamaTokenizer,
    Trainer,
    TrainingArguments,
)


def load_config(path: Path) -> LlamaConfig:
    data = json.loads(path.read_text(encoding="utf-8"))
    return LlamaConfig(**data)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Train YN base model (Llama-style).")
    parser.add_argument("--config", default="configs/base_125m.json", help="Model config JSON.")
    parser.add_argument("--tokenizer", default="artifacts/tokenizer", help="Tokenizer folder.")
    parser.add_argument("--corpus", default="corpus/base_corpus.txt", help="Training corpus.")
    parser.add_argument("--output", default="checkpoints/yn_base", help="Checkpoint output dir.")
    parser.add_argument("--block-size", type=int, default=4096, help="Sequence length.")
    parser.add_argument("--batch-size", type=int, default=1, help="Per-device batch size.")
    parser.add_argument("--grad-accum", type=int, default=8, help="Gradient accumulation steps.")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate.")
    parser.add_argument("--epochs", type=int, default=1, help="Training epochs.")
    parser.add_argument("--save-steps", type=int, default=500, help="Save checkpoint every N steps.")
    parser.add_argument("--resume", default="", help="Resume from checkpoint path.")
    parser.add_argument("--grad-checkpoint", action="store_true", help="Enable gradient checkpointing.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--num-proc",
        type=int,
        default=max(1, min(cpu_count() - 1, 8)),
        help="CPU workers for dataset.map.",
    )
    parser.add_argument(
        "--tok-batch-size",
        type=int,
        default=1000,
        help="Batch size for tokenizer map.",
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Use streaming dataset to start training without full precompute.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="Optional max train steps (0 = disabled).",
    )
    args = parser.parse_args(argv)

    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    else:
        print("WARNING: CUDA not available; training will run on CPU.")

    if args.streaming and args.max_steps <= 0:
        args.max_steps = 1000
        print("Streaming enabled; --max-steps not set, defaulting to 1000.")

    tokenizer = LlamaTokenizer.from_pretrained(args.tokenizer, use_fast=False)
    tokenizer.model_max_length = args.block_size
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.unk_token

    resume_path = Path(args.resume) if args.resume else None
    torch_version = tuple(int(part) for part in torch.__version__.split("+")[0].split(".")[:2])

    if resume_path and resume_path.exists() and torch_version < (2, 6):
        print("Torch < 2.6 detected; resuming weights only (optimizer state reset).")
        model = LlamaForCausalLM.from_pretrained(str(resume_path))
        args.resume = ""
    else:
        config = load_config(Path(args.config))
        model = LlamaForCausalLM(config)
    if args.grad_checkpoint:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    dataset = load_dataset("text", data_files={"train": args.corpus}, streaming=args.streaming)

    def tokenize_fn(example):
        return tokenizer(example["text"])

    map_kwargs = {
        "batched": True,
        "remove_columns": ["text"],
        "batch_size": args.tok_batch_size,
    }
    if not args.streaming:
        map_kwargs["num_proc"] = args.num_proc

    print(
        "Tokenizing... (streaming=%s, num_proc=%s, batch_size=%s)"
        % (args.streaming, map_kwargs.get("num_proc", "n/a"), args.tok_batch_size)
    )
    tokenized = dataset["train"].map(tokenize_fn, **map_kwargs)

    def group_texts(examples):
        concatenated = {k: sum(examples[k], []) for k in examples.keys()}
        total_length = len(concatenated["input_ids"])
        total_length = (total_length // args.block_size) * args.block_size
        result = {
            k: [t[i : i + args.block_size] for i in range(0, total_length, args.block_size)]
            for k, t in concatenated.items()
        }
        result["labels"] = result["input_ids"].copy()
        return result

    if args.streaming:
        lm_dataset = tokenized.map(group_texts, batched=True)
    else:
        lm_dataset = tokenized.map(group_texts, batched=True, num_proc=args.num_proc)
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    training_args = TrainingArguments(
        output_dir=args.output,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps if args.max_steps > 0 else -1,
        fp16=torch.cuda.is_available(),
        seed=args.seed,
        save_steps=args.save_steps,
        save_total_limit=3,
        logging_steps=50,
        report_to="none",
        save_safetensors=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=lm_dataset,
        data_collator=data_collator,
    )

    resume = args.resume if args.resume else None
    trainer.train(resume_from_checkpoint=resume)
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)

    print(f"Saved model to {args.output}")


if __name__ == "__main__":
    main()
