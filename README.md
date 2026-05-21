 # YN Base Model

Llama-style base model training repo (125M target). Data stays outside this repo.

## Setup

```bash
uv sync
```

## One Command (Recommended)

```bash
uv run python scripts/run_all.py --grad-checkpoint
```

This uses default paths for datasets and tokenizer artifacts.

## Manual Steps

### 1) Prepare Tokenizer

Copy your tokenizer artifacts into a local folder for Transformers:

```bash
uv run python scripts/prepare_tokenizer.py ^
  --spm-model "PATH\\TO\\yn_50k.model" ^
  --spm-vocab "PATH\\TO\\yn_50k.vocab" ^
  --output "artifacts\\tokenizer"
```

### 2) Build Training Corpus (40% books / 60% lang)

```bash
uv run python scripts/build_corpus.py ^
  --books "C:\\Users\\hamza\\Desktop\\data\\datasets\\books" ^
  --lang "C:\\Users\\hamza\\Desktop\\data\\datasets\\lang" ^
  --output "corpus\\base_corpus.txt" ^
  --book-ratio 0.4
```

### 3) Train Base Model

```bash
uv run python scripts/train_base.py ^
  --config "configs\\base_125m.json" ^
  --tokenizer "artifacts\\tokenizer" ^
  --corpus "corpus\\base_corpus.txt" ^
  --output "checkpoints\\yn_base" ^
  --block-size 4096 ^
  --batch-size 1 ^
  --grad-accum 8 ^
  --lr 2e-4 ^
  --epochs 1 ^
  --grad-checkpoint
```

Resume from a checkpoint:
```bash
uv run python scripts/train_base.py --resume "checkpoints\\yn_base\\checkpoint-XXXX"
```

## Notes

- Training uses GPU if available (FP16); CPU otherwise.
- Adjust `batch-size` and `grad-accum` to fit GPU memory.
- Download the model weights from [here](https://drive.google.com/drive/folders/1LXFEzBsSEm4KBo-3dJ1m-oVr0d6wt-Ta?usp=drive_link).
