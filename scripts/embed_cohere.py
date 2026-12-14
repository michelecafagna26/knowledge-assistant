import argparse
import os
from pathlib import Path

import cohere
import numpy as np
import polars as pl
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = ROOT / "data" / "corpus.parquet"
QUERY_PATHS = {
    "val": ROOT / "data" / "queries_val.parquet",
    "test": ROOT / "data" / "queries_test.parquet",
}
CORPUS_OUTPUT_DIR = ROOT / "data" / "embeddings" / "corpus_cohere"
QUERY_OUTPUT_DIR = ROOT / "data" / "embeddings" / "queries_cohere"
MODEL = "embed-v5.0-fast"
BATCH_SIZE = 96


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Cohere embeddings.")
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


def embed_texts(
    client: cohere.ClientV2,
    texts: list[str],
    input_type: str,
    output_dir: Path,
    description: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    starts = range(0, len(texts), BATCH_SIZE)
    embedding_dimension = None
    for batch_num, start in enumerate(
        tqdm(starts, desc=f"Embedding {description} batches", unit="batch")
    ):
        batch = texts[start : start + BATCH_SIZE]
        response = client.embed(
            model=MODEL,
            texts=batch,
            input_type=input_type,
            embedding_types=["float"],
        )
        embeddings = response.embeddings.float_

        if embeddings is None or len(embeddings) != len(batch):
            received = 0 if embeddings is None else len(embeddings)
            raise RuntimeError(f"Expected {len(batch)} embeddings, received {received}")

        batch_embeddings = np.asarray(embeddings, dtype=np.float32)
        if batch_embeddings.ndim != 2:
            raise RuntimeError(
                f"Expected a 2D embedding array, got shape {batch_embeddings.shape}"
            )
        if embedding_dimension is None:
            embedding_dimension = batch_embeddings.shape[1]
        elif batch_embeddings.shape[1] != embedding_dimension:
            raise RuntimeError("Cohere returned inconsistent embedding dimensions")

        np.save(output_dir / f"batch_{batch_num:05d}.npy", batch_embeddings)


def embed_corpus(client: cohere.ClientV2) -> None:
    texts = pl.read_parquet(CORPUS_PATH).get_column("text").to_list()
    validate_texts(texts, "corpus texts", CORPUS_PATH)
    embed_texts(
        client,
        texts,
        input_type="search_document",
        output_dir=CORPUS_OUTPUT_DIR,
        description="corpus",
    )


def embed_queries(client: cohere.ClientV2) -> None:
    texts_by_split = {
        split: pl.read_parquet(path).get_column("query_text").to_list()
        for split, path in QUERY_PATHS.items()
    }
    for split, texts in texts_by_split.items():
        validate_texts(texts, f"{split} query texts", QUERY_PATHS[split])

    for split, texts in texts_by_split.items():
        embed_texts(
            client,
            texts,
            input_type="search_query",
            output_dir=QUERY_OUTPUT_DIR / split,
            description=f"{split} query",
        )


def main() -> None:
    args = parse_args()
    api_key = os.environ.get("COHERE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Set COHERE_API_KEY in the environment before running this script"
        )

    client = cohere.ClientV2(api_key=api_key)
    if args.type == "corpus":
        embed_corpus(client)
    elif args.type == "query":
        embed_queries(client)
    else:
        raise ValueError(f"Unsupported embedding type: {args.type}")


if __name__ == "__main__":
    main()
