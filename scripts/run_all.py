import argparse
from pathlib import Path

from build_corpus import main as build_corpus_main
from prepare_tokenizer import main as prepare_tokenizer_main
from train_base import main as train_base_main


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare tokenizer, build corpus, and train base model.")
    parser.add_argument(
        "--spm-model",
        default=r"C:\Users\hamza\projects\cal\yn\yn-tokenizer\artifacts\yn_50k.model",
        help="Path to SentencePiece model.",
    )
    parser.add_argument(
        "--spm-vocab",
        default=r"C:\Users\hamza\projects\cal\yn\yn-tokenizer\artifacts\yn_50k.vocab",
        help="Path to SentencePiece vocab.",
    )
    parser.add_argument(
        "--force-tokenizer",
        action="store_true",
        help="Rebuild tokenizer even if it already exists.",
    )
    parser.add_argument(
        "--books",
        default=r"C:\Users\hamza\Desktop\data\datasets\books",
        help="Books dataset folder.",
    )
    parser.add_argument(
        "--lang",
        default=r"C:\Users\hamza\Desktop\data\datasets\lang",
        help="Lang dataset folder.",
    )
    parser.add_argument(
        "--study-texts",
        default=r"C:\Users\hamza\Desktop\data\datasets\study_texts",
        help="Study texts dataset folder.",
    )
    parser.add_argument(
        "--practice-kits",
        default=r"C:\Users\hamza\Desktop\data\datasets\practice_kits",
        help="Practice kits dataset folder.",
    )
    parser.add_argument(
        "--topic-datasets",
        default=r"C:\Users\hamza\Desktop\data\datasets\topic_datasets",
        help="Topic datasets folder.",
    )
    parser.add_argument(
        "--book-ratio",
        type=float,
        default=0.4,
        help="Books ratio in corpus.",
    )
    parser.add_argument(
        "--ratio-new",
        type=float,
        default=0.6,
        help="Ratio for study_texts + practice_kits.",
    )
    parser.add_argument(
        "--ratio-books",
        type=float,
        default=0.25,
        help="Ratio for books.",
    )
    parser.add_argument(
        "--ratio-lang-topic",
        type=float,
        default=0.15,
        help="Ratio for lang + topic_datasets.",
    )
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=0,
        help="Cap corpus size in bytes (0 = auto for max-steps, or no cap if max-steps=0).",
    )
    parser.add_argument(
        "--force-corpus",
        action="store_true",
        help="Rebuild corpus even if it already exists.",
    )
    parser.add_argument(
        "--output-dir",
        default=r"checkpoints\yn_base",
        help="Checkpoint output directory.",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=4096,
        help="Sequence length.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Per-device batch size.",
    )
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=8,
        help="Gradient accumulation steps.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=2e-4,
        help="Learning rate.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="Training epochs.",
    )
    parser.add_argument(
        "--save-steps",
        type=int,
        default=100,
        help="Save checkpoint every N steps.",
    )
    parser.add_argument(
        "--resume",
        default="",
        help="Resume from checkpoint path (auto-detects latest if empty).",
    )
    parser.add_argument(
        "--num-proc",
        type=int,
        default=8,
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
    parser.add_argument(
        "--grad-checkpoint",
        action="store_true",
        help="Enable gradient checkpointing.",
    )
    args = parser.parse_args()

    max_bytes = args.max_bytes
    if max_bytes == 0 and args.max_steps > 0:
        tokens_per_step = args.batch_size * args.block_size * args.grad_accum
        tokens_needed = tokens_per_step * args.max_steps
        bytes_per_token = 5.5
        max_bytes = int(tokens_needed * bytes_per_token * 1.1)
        print(f"Auto-capping corpus to ~{max_bytes} bytes based on max-steps.")

    tokenizer_dir = Path("artifacts\\tokenizer")
    if args.force_tokenizer or not tokenizer_dir.exists():
        prepare_tokenizer_main(
            [
                "--spm-model",
                args.spm_model,
                "--spm-vocab",
                args.spm_vocab,
                "--output",
                str(tokenizer_dir),
            ]
        )
    else:
        print(f"Using existing tokenizer at {tokenizer_dir}")

    corpus_path = Path("corpus\\base_corpus.txt")
    if args.force_corpus or not corpus_path.exists():
        build_corpus_main(
            [
                "--books",
                args.books,
                "--lang",
                args.lang,
                "--study-texts",
                args.study_texts,
                "--practice-kits",
                args.practice_kits,
                "--topic-datasets",
                args.topic_datasets,
                "--output",
                str(corpus_path),
                "--book-ratio",
                str(args.book_ratio),
                "--ratio-new",
                str(args.ratio_new),
                "--ratio-books",
                str(args.ratio_books),
                "--ratio-lang-topic",
                str(args.ratio_lang_topic),
                "--max-bytes",
                str(max_bytes),
            ]
        )
    else:
        print(f"Using existing corpus at {corpus_path}")

    train_args = [
        "--config",
        "configs\\base_125m.json",
        "--tokenizer",
        "artifacts\\tokenizer",
        "--corpus",
        "corpus\\base_corpus.txt",
        "--output",
        args.output_dir,
        "--block-size",
        str(args.block_size),
        "--batch-size",
        str(args.batch_size),
        "--grad-accum",
        str(args.grad_accum),
        "--lr",
        str(args.lr),
        "--epochs",
        str(args.epochs),
        "--save-steps",
        str(args.save_steps),
        "--num-proc",
        str(args.num_proc),
        "--tok-batch-size",
        str(args.tok_batch_size),
        "--max-steps",
        str(args.max_steps),
    ]
    resume_path = args.resume
    if not resume_path:
        output_dir = Path(args.output_dir)
        if output_dir.exists():
            checkpoints = list(output_dir.glob("checkpoint-*"))
            def checkpoint_step(path: Path) -> int:
                try:
                    return int(path.name.split("-")[-1])
                except Exception:
                    return -1
            checkpoints = [p for p in checkpoints if p.is_dir()]
            if checkpoints:
                checkpoints.sort(key=checkpoint_step, reverse=True)
                resume_path = str(checkpoints[0])
                print(f"Auto-resuming from {resume_path}")
    if resume_path:
        train_args.extend(["--resume", resume_path])
    if args.streaming:
        train_args.append("--streaming")
    if args.grad_checkpoint:
        train_args.append("--grad-checkpoint")

    train_base_main(train_args)


if __name__ == "__main__":
    main()
