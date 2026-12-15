import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import polars as pl
from pydantic_ai import Agent
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rag import RAGAnswer, create_rag_agent


DEFAULT_RERANKED_PATH = (
    ROOT
    / "results"
    / "llm_reranked_cohere_top100_test_with_confidence.parquet"
)
DEFAULT_QUERIES_PATH = ROOT / "data" / "queries_test.parquet"
DEFAULT_CORPUS_PATH = ROOT / "data" / "corpus.parquet"
DEFAULT_OUTPUT_PATH = ROOT / "results" / "rag_answers_test.parquet"
DEFAULT_MAX_CONCURRENCY = 2
DEFAULT_TOP_K = 50


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate RAG answers for the test query set."
    )
    parser.add_argument("--reranked", type=Path, default=DEFAULT_RERANKED_PATH)
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES_PATH)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Number of top reranked candidates to pass to the RAG agent",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=DEFAULT_MAX_CONCURRENCY,
        help="Maximum concurrent RAG requests",
    )
    return parser.parse_args()


async def generate(args: argparse.Namespace) -> pl.DataFrame:
    if args.top_k < 1:
        raise ValueError("--top-k must be at least 1")
    if args.max_concurrency < 1:
        raise ValueError("--max-concurrency must be at least 1")
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("Set OPENAI_API_KEY before generating RAG answers")

    reranked = pl.read_parquet(args.reranked)
    queries = pl.read_parquet(args.queries).select(
        pl.col("id").alias("query_id"),
        "query_text",
        "answer_text",
        "relevant_ids",
    )
    corpus = pl.read_parquet(args.corpus).select("id", "text")

    reranked = reranked.join(
        queries.select("query_id", "query_text"),
        on="query_id",
        how="left",
    )

    if reranked["query_id"].null_count():
        raise RuntimeError("Reranked results contain null query IDs")
    if reranked["query_text"].null_count():
        missing_ids = reranked.filter(pl.col("query_text").is_null())[
            "query_id"
        ].unique().to_list()
        raise RuntimeError(
            f"Reranked query IDs are missing from {args.queries}: "
            f"{missing_ids[:10]}"
        )

    query_ids = queries["query_id"].to_list()
    reranked_ids = reranked["query_id"].to_list()
    if len(set(reranked_ids)) != len(reranked_ids):
        raise RuntimeError("Reranked results contain duplicate query IDs")
    if set(reranked_ids) != set(query_ids):
        missing = sorted(set(query_ids) - set(reranked_ids))
        unexpected = sorted(set(reranked_ids) - set(query_ids))
        raise RuntimeError(
            "Reranked/query IDs do not match; "
            f"missing={missing[:10]}, unexpected={unexpected[:10]}"
        )

    documents_by_id: dict[str, str] = dict(corpus.iter_rows())
    rag_agent: Agent[None, RAGAnswer] = create_rag_agent()
    request_limit = asyncio.Semaphore(args.max_concurrency)

    async def run_query(
        query: dict[str, object],
        progress: tqdm,
    ) -> dict[str, object]:
        doc_ids = list(query["doc_ids"])
        labels = list(query["labels"])
        if len(doc_ids) != len(labels):
            raise RuntimeError(
                f"Query {query['query_id']} has mismatched doc_ids and labels"
            )

        context_doc_ids = [
            doc_id
            for doc_id, label in zip(doc_ids, labels, strict=True)
            if label != "NR"
        ][: args.top_k]
        missing_ids = [
            doc_id
            for doc_id in context_doc_ids
            if doc_id not in documents_by_id
        ]
        if missing_ids:
            raise RuntimeError(
                f"Query {query['query_id']} references missing corpus documents: "
                f"{missing_ids[:10]}"
            )

        documents = [
            {"doc_id": doc_id, "text": documents_by_id[doc_id]}
            for doc_id in context_doc_ids
        ]
        agent_input = json.dumps(
            {"query": query["query_text"], "documents": documents},
            ensure_ascii=False,
        )

        async with request_limit:
            result = await rag_agent.run(agent_input)
        answer = result.output
        cited_doc_ids = answer.cited_doc_id or []
        context_by_id = set(context_doc_ids)
        unsupported_ids = [
            doc_id for doc_id in cited_doc_ids if doc_id not in context_by_id
        ]
        if unsupported_ids:
            progress.update(1)
            return {
                "query_id": query["query_id"],
                "answer": "I don't have enough information to answer the question.",
                "cited_doc_ids": [],
                "has_enough_information": False,
            }

        progress.update(1)
        return {
            "query_id": query["query_id"],
            "answer": answer.answer,
            "cited_doc_ids": cited_doc_ids,
            "has_enough_information": answer.has_enough_information,
        }

    query_rows = reranked.iter_rows(named=True)
    with tqdm(total=reranked.height, desc="Generating RAG test answers") as progress:
        async with asyncio.TaskGroup() as task_group:
            tasks = [
                task_group.create_task(run_query(query, progress))
                for query in query_rows
            ]
    answer_rows = [task.result() for task in tasks]

    if len(answer_rows) != queries.height:
        raise RuntimeError(
            f"Expected {queries.height} test answers, got {len(answer_rows)}"
        )

    answer_df = pl.DataFrame(
        answer_rows,
        schema_overrides={
            "cited_doc_ids": pl.List(pl.String),
            "has_enough_information": pl.Boolean,
        },
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    answer_df.write_parquet(args.output)
    return answer_df


def main() -> None:
    args = parse_args()
    answer_df = asyncio.run(generate(args))
    print(
        f"Saved {answer_df.height} test answers to {args.output}"
    )


if __name__ == "__main__":
    main()
