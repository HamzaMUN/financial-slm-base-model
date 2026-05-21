import argparse
import json
from pathlib import Path


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Prepare tokenizer folder for Transformers.")
    parser.add_argument("--spm-model", required=True, help="SentencePiece model file.")
    parser.add_argument("--spm-vocab", required=True, help="SentencePiece vocab file.")
    parser.add_argument("--output", default="artifacts/tokenizer", help="Tokenizer output directory.")
    args = parser.parse_args(argv)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    model_path = Path(args.spm_model)
    vocab_path = Path(args.spm_vocab)
    (out_dir / "tokenizer.model").write_bytes(model_path.read_bytes())
    (out_dir / "tokenizer.vocab").write_bytes(vocab_path.read_bytes())

    tokenizer_config = {
        "model_type": "llama",
        "bos_token": "<s>",
        "eos_token": "</s>",
        "unk_token": "<unk>",
        "pad_token": "<unk>",
        "add_bos_token": True,
        "add_eos_token": False
    }
    (out_dir / "tokenizer_config.json").write_text(
        json.dumps(tokenizer_config, indent=2),
        encoding="utf-8",
    )

    special_tokens = {
        "unk_token": "<unk>",
        "bos_token": "<s>",
        "eos_token": "</s>",
        "pad_token": "<unk>"
    }
    (out_dir / "special_tokens_map.json").write_text(
        json.dumps(special_tokens, indent=2),
        encoding="utf-8",
    )

    print(f"Tokenizer prepared at {out_dir}")


if __name__ == "__main__":
    main()
