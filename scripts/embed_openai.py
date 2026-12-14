import argparse
from pathlib import Path

import numpy as np
import polars as pl
from openai import OpenAI
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = ROOT / "data" / "corpus.parquet"
QUERY_PATHS = {
    "val": ROOT / "data" / "queries_val.parquet",
    "test": ROOT / "data" / "queries_test.parquet",
}
CORPUS_OUTPUT_DIR = ROOT / "data" / "embeddings" / "corpus_openai"
QUERY_OUTPUT_DIR = ROOT / "data" / "embeddings" / "queries_openai"
MODEL = "text-embedding-3-small"
BATCH_SIZE = 128


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate OpenAI embeddings.")
    parser.add_argument(
        "--type",
        choices=("corpus", "query"),
        required=True,
        help="Whether to embed the corpus or query splits.",
    )
    return parser.parse_args()


def validate_texts(texts: list[str], description: str, path: Path) -> None:
    if not texts:
        raise ValueError(f"No {description} found in {path}")
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError(f"{description.capitalize()} must all be non-empty strings")


def embed_corpus(client: OpenAI) -> None:
    texts = pl.read_parquet(CORPUS_PATH).get_column("text").to_list()
    validate_texts(texts, "corpus texts", CORPUS_PATH)
    CORPUS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    starts = range(0, len(texts), BATCH_SIZE)
    for batch_num, start in enumerate(
        tqdm(starts, desc="Embedding batches", unit="batch")
    ):
        batch = texts[start : start + BATCH_SIZE]
        response = client.embeddings.create(model=MODEL, input=batch)
        embeddings = sorted(response.data, key=lambda item: item.index)

        if len(embeddings) != len(batch):
            raise RuntimeError(
                f"Expected {len(batch)} embeddings, received {len(embeddings)}"
            )

        batch_embeddings = np.asarray(
            [item.embedding for item in embeddings], dtype=np.float32
        )
        np.save(CORPUS_OUTPUT_DIR / f"batch_{batch_num:05d}.npy", batch_embeddings)


def embed_queries(client: OpenAI) -> None:
    texts_by_split = {
        split: pl.read_parquet(path).get_column("query_text").to_list()
        for split, path in QUERY_PATHS.items()
    }
    for split, texts in texts_by_split.items():
        validate_texts(texts, f"{split} query texts", QUERY_PATHS[split])

    for split, texts in texts_by_split.items():
        split_output_dir = QUERY_OUTPUT_DIR / split
        split_output_dir.mkdir(parents=True, exist_ok=True)
        response = client.embeddings.create(model=MODEL, input=texts)
        embeddings = sorted(response.data, key=lambda item: item.index)

        if len(embeddings) != len(texts):
            raise RuntimeError(
                f"Expected {len(texts)} embeddings, received {len(embeddings)}"
            )

        query_embeddings = np.asarray(
            [item.embedding for item in embeddings], dtype=np.float32
        )
        np.save(split_output_dir / f"queries_{split}.npy", query_embeddings)


def main() -> None:
    args = parse_args()
    client = OpenAI()
    if args.type == "corpus":
        embed_corpus(client)
    elif args.type == "query":
        embed_queries(client)
    else:
        raise ValueError(f"Unsupported embedding type: {args.type}")


if __name__ == "__main__":
    main()
