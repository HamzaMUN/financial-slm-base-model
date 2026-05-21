import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, Iterator, List


def iter_records(path: Path) -> Iterator[dict]:
    if path.suffix == ".csv":
        try:
            with path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    if isinstance(row, dict):
                        yield row
        except Exception:
            return
        return

    if path.suffix == ".parquet":
        try:
            import pyarrow.parquet as pq
        except Exception:
            return
        try:
            parquet = pq.ParquetFile(path)
        except Exception:
            return
        columns = parquet.schema.names
        text_col = "text" if "text" in columns else None
        if not text_col:
            return
        for batch in parquet.iter_batches(columns=[text_col], batch_size=1024):
            values = batch.column(0).to_pylist()
            for value in values:
                if isinstance(value, str):
                    yield {text_col: value}
        return

    if path.suffix == ".json":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    yield item
        elif isinstance(data, dict):
            yield data
        return

    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except Exception:
            continue
        if isinstance(item, dict):
            yield item


def iter_texts(path: Path) -> Iterator[str]:
    for item in iter_records(path):
        if "text" in item and isinstance(item.get("text"), str):
            text = item.get("text", "")
            if text.strip():
                yield text.replace("\r", "")
            continue
        if "question" in item and "answer" in item:
            question = item.get("question")
            answer = item.get("answer")
            if isinstance(question, str) and isinstance(answer, str):
                parts = [f"Question: {question.strip()}", f"Answer: {answer.strip()}"]
                justification = item.get("justification")
                if isinstance(justification, str) and justification.strip():
                    parts.append(f"Explanation: {justification.strip()}")
                yield "\n".join(parts).replace("\r", "")
            continue
        if "description" in item and isinstance(item.get("description"), str):
            text = item.get("description", "")
            if text.strip():
                yield text.replace("\r", "")
            continue
        if "word" in item and "definition" in item:
            word = item.get("word", "")
            definition = item.get("definition", "")
            if isinstance(word, str) and isinstance(definition, str):
                merged = f"{word.strip()}: {definition.strip()}".strip()
                if merged.strip():
                    yield merged.replace("\r", "")
            continue
        parts = []
        for key in ("instruction", "input", "output"):
            val = item.get(key)
            if isinstance(val, str) and val.strip():
                parts.append(val.strip())
        if parts:
            yield "\n".join(parts).replace("\r", "")


def count_lines(path: Path) -> int:
    if path.suffix == ".csv":
        try:
            with path.open("r", encoding="utf-8", newline="") as handle:
                return sum(1 for _ in csv.DictReader(handle))
        except Exception:
            return 0
    if path.suffix == ".parquet":
        try:
            import pyarrow.parquet as pq
        except Exception:
            return 0
        try:
            parquet = pq.ParquetFile(path)
        except Exception:
            return 0
        return parquet.metadata.num_rows
    return sum(1 for _ in iter_texts(path))


def cycle_texts(paths: List[Path]) -> Iterator[str]:
    while True:
        for path in paths:
            for text in iter_texts(path):
                yield text


def collect_paths(root: Path) -> List[Path]:
    return (
        list(root.rglob("*.jsonl"))
        + list(root.rglob("*.json"))
        + list(root.rglob("*.parquet"))
        + list(root.rglob("*.csv"))
    )


def write_lines(out_path: Path, books: List[Path], lang: List[Path], book_ratio: float, max_bytes: int = 0) -> int:
    book_count = sum(count_lines(p) for p in books)
    lang_count = sum(count_lines(p) for p in lang)
    total = book_count + lang_count
    if total == 0:
        return 0

    target_book = int(total * book_ratio)
    target_lang = total - target_book
    if book_count < target_book:
        # oversample books
        target_book = target_book
    else:
        target_book = book_count
        target_lang = int(target_book * (1 - book_ratio) / book_ratio)

    written = 0
    total_bytes = 0
    with out_path.open("w", encoding="utf-8") as out:
        # books
        for path in books:
            for text in iter_texts(path):
                encoded = text.encode("utf-8")
                total_bytes += len(encoded) + 1
                if max_bytes and total_bytes > max_bytes:
                    return written
                out.write(text + "\n")
                written += 1
        if written < target_book:
            for text in cycle_texts(books):
                encoded = text.encode("utf-8")
                total_bytes += len(encoded) + 1
                if max_bytes and total_bytes > max_bytes:
                    return written
                out.write(text + "\n")
                written += 1
                if written >= target_book:
                    break

        # lang
        lang_written = 0
        for path in lang:
            for text in iter_texts(path):
                encoded = text.encode("utf-8")
                total_bytes += len(encoded) + 1
                if max_bytes and total_bytes > max_bytes:
                    return written
                out.write(text + "\n")
                lang_written += 1
                if lang_written >= target_lang:
                    break
            if lang_written >= target_lang:
                break
        if lang_written < target_lang:
            for text in cycle_texts(lang):
                encoded = text.encode("utf-8")
                total_bytes += len(encoded) + 1
                if max_bytes and total_bytes > max_bytes:
                    return written
                out.write(text + "\n")
                lang_written += 1
                if lang_written >= target_lang:
                    break
        written += lang_written

    return written


def write_mixed_lines(
    out_path: Path,
    sources: Dict[str, List[Path]],
    ratios: Dict[str, float],
    max_bytes: int = 0,
) -> int:
    counts: Dict[str, int] = {}
    for name, paths in sources.items():
        counts[name] = sum(count_lines(p) for p in paths)
    if any(counts.get(name, 0) == 0 for name in ratios.keys()):
        missing = [name for name in ratios.keys() if counts.get(name, 0) == 0]
        raise SystemExit(f"Missing data for sources: {', '.join(missing)}")

    iterators = {name: cycle_texts(paths) for name, paths in sources.items()}
    written = 0
    total_bytes = 0

    keys = [name for name in ratios.keys() if ratios[name] > 0]
    if not keys:
        return 0

    if max_bytes:
        weights = {name: max(1, int(round(ratios[name] * 100))) for name in keys}
        order = []
        for name in keys:
            order.extend([name] * weights[name])
        idx = 0
        with out_path.open("w", encoding="utf-8") as out:
            while total_bytes <= max_bytes:
                name = order[idx % len(order)]
                text = next(iterators[name])
                encoded = text.encode("utf-8")
                total_bytes += len(encoded) + 1
                if total_bytes > max_bytes:
                    break
                out.write(text + "\n")
                written += 1
                idx += 1
        return written

    scale = max(counts[name] / ratios[name] for name in keys)
    targets = {name: int(math.ceil(scale * ratios[name])) for name in keys}
    remaining = targets.copy()

    with out_path.open("w", encoding="utf-8") as out:
        while any(remaining[name] > 0 for name in remaining.keys()):
            for name in keys:
                if remaining[name] <= 0:
                    continue
                text = next(iterators[name])
                out.write(text + "\n")
                remaining[name] -= 1
                written += 1

    return written


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Build base-model training corpus.")
    parser.add_argument("--books", required=True, help="Books folder (jsonl).")
    parser.add_argument("--lang", required=True, help="Lang folder (jsonl).")
    parser.add_argument("--study-texts", default="", help="Study texts folder.")
    parser.add_argument("--practice-kits", default="", help="Practice kits folder.")
    parser.add_argument("--topic-datasets", default="", help="Topic datasets folder.")
    parser.add_argument("--output", default="corpus/base_corpus.txt", help="Output corpus file.")
    parser.add_argument("--book-ratio", type=float, default=0.4, help="Books ratio (0-1).")
    parser.add_argument("--ratio-new", type=float, default=0.0, help="Ratio for study+practice.")
    parser.add_argument("--ratio-books", type=float, default=0.0, help="Ratio for books.")
    parser.add_argument("--ratio-lang-topic", type=float, default=0.0, help="Ratio for lang+topic.")
    parser.add_argument("--max-bytes", type=int, default=0, help="Cap corpus size in bytes (0 = no cap).")
    args = parser.parse_args(argv)

    books_root = Path(args.books)
    lang_root = Path(args.lang)
    books = collect_paths(books_root)
    lang = collect_paths(lang_root)
    if not books or not lang:
        raise SystemExit("Missing books or lang files.")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.ratio_new > 0 or args.ratio_books > 0 or args.ratio_lang_topic > 0:
        if args.ratio_new + args.ratio_books + args.ratio_lang_topic <= 0:
            raise SystemExit("At least one ratio must be > 0.")
        study_paths: List[Path] = []
        practice_paths: List[Path] = []
        topic_paths: List[Path] = []
        if args.study_texts:
            study_paths = collect_paths(Path(args.study_texts))
        if args.practice_kits:
            practice_paths = collect_paths(Path(args.practice_kits))
        if args.topic_datasets:
            topic_paths = collect_paths(Path(args.topic_datasets))
        new_paths = study_paths + practice_paths
        lang_topic_paths = lang + topic_paths
        sources = {
            "new": new_paths,
            "books": books,
            "lang_topic": lang_topic_paths,
        }
        ratios = {
            "new": args.ratio_new,
            "books": args.ratio_books,
            "lang_topic": args.ratio_lang_topic,
        }
        total = write_mixed_lines(out_path, sources, ratios, max_bytes=args.max_bytes)
    else:
        total = write_lines(out_path, books, lang, args.book_ratio, max_bytes=args.max_bytes)
    print(f"Wrote {total} lines to {out_path}")


if __name__ == "__main__":
    main()
