import asyncio
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import polars as pl
from pydantic_ai import Agent
from rich.cells import cell_len
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.timer import Timer
from textual.widgets import Button, Footer, Header, Static, TextArea

from src.rag import (
    DEFAULT_CORPUS_PATH,
    RAGAnswer,
    Reranker,
    Retriever,
    create_rag_agent,
    query_guardrail,
)


RETRIEVAL_LIMIT = 100
CONTEXT_LIMIT = 50


@dataclass(frozen=True)
class RAGQueryResult:
    answer: RAGAnswer
    sources: tuple[tuple[str, str], ...]


class RAGWorkflow:
    """Run retrieval, reranking, and grounded answer generation for one query."""

    def __init__(
        self,
        retriever: Retriever | None = None,
        reranker: Reranker | None = None,
        agent: Agent[None, RAGAnswer] | None = None,
        corpus_path: Path = DEFAULT_CORPUS_PATH,
    ) -> None:
        """Load corpus text and initialize any pipeline components not provided."""
        if not corpus_path.is_file():
            raise FileNotFoundError(f"Corpus parquet not found: {corpus_path}")

        corpus = pl.read_parquet(corpus_path).select("id", "text")
        self.documents_by_id: dict[str, str] = dict(corpus.iter_rows())
        self.retriever = (
            retriever
            if retriever is not None
            else Retriever(corpus_path=corpus_path)
        )
        self.reranker = reranker if reranker is not None else Reranker()
        self.agent = agent if agent is not None else create_rag_agent()

    def answer(self, query: str) -> RAGQueryResult:
        """Retrieve and rerank context, then return an answer with cited source text."""
        if not query.strip():
            raise ValueError("Query must not be empty")
        if not query_guardrail(query, client=self.reranker.client):
            raise ValueError(
                "Query is out of scope. Ask about LangChain and its ecosystem."
            )

        retrieved_ids, _ = self.retriever.retrieve(query, k=RETRIEVAL_LIMIT)
        candidates: list[tuple[str, str]] = []
        missing_ids: list[str] = []
        for retrieved_id in retrieved_ids:
            doc_id = str(retrieved_id)
            text = self.documents_by_id.get(doc_id)
            if text is None:
                missing_ids.append(doc_id)
            else:
                candidates.append((doc_id, text))
        if missing_ids:
            raise RuntimeError(
                f"Retrieved document IDs are missing from the corpus: {missing_ids}"
            )

        ranked = self.reranker.rerank(query, candidates)
        context_documents: list[dict[str, str]] = []
        for _, doc_id, text, score in ranked:
            if self.reranker.most_likely_label_code(score) == "NR":
                continue
            context_documents.append({"doc_id": doc_id, "text": text})
            if len(context_documents) == CONTEXT_LIMIT:
                break

        agent_input = json.dumps(
            {"query": query, "documents": context_documents},
            ensure_ascii=False,
        )
        answer = self.agent.run_sync(agent_input).output

        context_by_id = {
            document["doc_id"]: document["text"] for document in context_documents
        }
        cited_doc_ids = answer.cited_doc_id or []
        unsupported_ids = [
            doc_id for doc_id in cited_doc_ids if doc_id not in context_by_id
        ]
        if unsupported_ids:
            answer = RAGAnswer(
                answer="I don't have enough information to answer the question.",
                has_enough_information=False,
                cited_doc_id=None,
            )
            sources = ()
            return RAGQueryResult(answer=answer, sources=sources)

        sources = tuple(
            (doc_id, context_by_id[doc_id])
            for doc_id in dict.fromkeys(cited_doc_ids)
        )
        return RAGQueryResult(answer=answer, sources=sources)


class RAGApp(App[None]):
    """Interactive terminal interface for the RAG workflow."""

    TITLE = "LangChain Documentation Assistant"
    BINDINGS = [("ctrl+q", "quit", "Quit")]
    CSS = """
    Screen {
        layout: vertical;
    }
    #query {
        height: 3;
        min-height: 3;
        max-height: 8;
        width: 1fr;
        margin: 0 1;
    }
    #query-row {
        height: auto;
        min-height: 3;
        max-height: 8;
        margin: 0 1;
    }
    #submit-query {
        height: 3;
        margin: 0 1;
    }
    #workspace {
        height: 1fr;
    }
    #answer-panel {
        width: 2fr;
        height: 1fr;
        margin: 0 1;
        padding: 1;
        border: round $primary;
    }
    #answer {
        height: 1fr;
        overflow-y: auto;
    }
    #sources-panel {
        width: 1fr;
        height: 1fr;
        margin: 0 1;
    }
    #source-list {
        height: 1fr;
        border: round $primary;
        padding: 1;
    }
    #source-content-scroll {
        height: 2fr;
        border: round $primary;
        padding: 1;
    }
    #status-row {
        height: 1;
    }
    #status {
        height: 1;
        padding: 0 1;
        width: 1fr;
    }
    #timer {
        width: 18;
        height: 1;
        padding: 0 1;
        text-align: right;
    }
    """

    def __init__(self, workflow: RAGWorkflow | None = None) -> None:
        super().__init__()
        self.workflow = workflow
        self._sources_by_button: dict[str, tuple[str, str]] = {}
        self._query_started_at: float | None = None
        self._query_timer: Timer | None = None

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="query-row"):
            yield TextArea(
                placeholder="Ask a question about LangChain...",
                id="query",
                disabled=self.workflow is None,
            )
            yield Button("Ask", id="submit-query", disabled=self.workflow is None)
        with Horizontal(id="workspace"):
            with Vertical(id="answer-panel"):
                yield Static(
                    "Enter a question to search the documentation.",
                    id="answer",
                    markup=False,
                )
            with Vertical(id="sources-panel"):
                yield Static("Cited sources", markup=False)
                yield VerticalScroll(id="source-list")
                with VerticalScroll(id="source-content-scroll"):
                    yield Static(
                        "Select a cited source to view its content.",
                        id="source-content",
                        markup=False,
                    )
        with Horizontal(id="status-row"):
            yield Static("Starting...", id="status", markup=False)
            yield Static("Elapsed: 0.0 s", id="timer", markup=False)
        yield Footer()

    async def on_mount(self) -> None:
        query_input = self.query_one("#query", TextArea)
        submit_button = self.query_one("#submit-query", Button)
        if self.workflow is None:
            self.query_one("#status", Static).update("Loading RAG components...")
            try:
                self.workflow = await asyncio.to_thread(RAGWorkflow)
            except Exception as exc:
                self.query_one("#answer", Static).update(
                    f"Could not initialize the RAG system: {exc}"
                )
                self.query_one("#status", Static).update(
                    "Initialization failed. Check the displayed error and API credentials."
                )
                return

        query_input.disabled = False
        submit_button.disabled = False
        query_input.focus()
        self.query_one("#status", Static).update(
            "Ready. Type a query and select Ask; press Ctrl+Q to quit."
        )

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        if event.text_area.id == "query":
            self._resize_query_area(event.text_area)

    def on_resize(self) -> None:
        self._resize_query_area(self.query_one("#query", TextArea))

    @staticmethod
    def _resize_query_area(query_input: TextArea) -> None:
        line_width = max(1, query_input.size.width - 2)
        logical_lines = query_input.text.splitlines() or [""]
        visual_line_count = sum(
            max(1, math.ceil(cell_len(line) / line_width))
            for line in logical_lines
        )
        query_input.styles.height = min(8, max(3, visual_line_count + 2))

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "submit-query":
            await self._submit_query()
            return

        if event.button.id is None:
            return
        source = self._sources_by_button.get(event.button.id)
        if source is None:
            return
        doc_id, text = source
        self.query_one("#source-content", Static).update(
            f"Document ID: {doc_id}\n\n{text}"
        )

    async def _submit_query(self) -> None:
        query_input = self.query_one("#query", TextArea)
        query = query_input.text.strip()
        if not query:
            self.query_one("#status", Static).update("Enter a non-empty query.")
            return
        if self.workflow is None:
            return

        query_input.disabled = True
        self.query_one("#submit-query", Button).disabled = True
        self.query_one("#answer", Static).update(
            "Retrieving and reranking documents, then generating an answer..."
        )
        self.query_one("#status", Static).update("Working...")
        self._start_timer()
        await self._set_sources(())

        try:
            result = await asyncio.to_thread(self.workflow.answer, query)
        except Exception as exc:
            self.query_one("#answer", Static).update(f"Request failed: {exc}")
            self.query_one("#status", Static).update(
                "The query failed. You can try again."
            )
        else:
            self.query_one("#answer", Static).update(result.answer.answer)
            await self._set_sources(result.sources)
            self.query_one("#status", Static).update(
                f"Done. {len(result.sources)} cited source(s)."
            )
        finally:
            self._stop_timer()
            query_input.disabled = False
            self.query_one("#submit-query", Button).disabled = False
            query_input.focus()

    def _start_timer(self) -> None:
        self._query_started_at = time.perf_counter()
        self._update_elapsed()
        self._query_timer = self.set_interval(0.1, self._update_elapsed)

    def _update_elapsed(self) -> None:
        if self._query_started_at is None:
            return
        elapsed = time.perf_counter() - self._query_started_at
        self.query_one("#timer", Static).update(f"Elapsed: {elapsed:.1f} s")

    def _stop_timer(self) -> None:
        if self._query_started_at is None:
            return
        elapsed = time.perf_counter() - self._query_started_at
        self._query_started_at = None
        if self._query_timer is not None:
            self._query_timer.stop()
            self._query_timer = None
        self.query_one("#timer", Static).update(f"Elapsed: {elapsed:.1f} s")

    async def _set_sources(self, sources: tuple[tuple[str, str], ...]) -> None:
        source_list = self.query_one("#source-list", VerticalScroll)
        await source_list.remove_children()
        self._sources_by_button.clear()
        self.query_one("#source-content", Static).update(
            "Select a cited source to view its content."
        )

        if not sources:
            await source_list.mount(
                Static("No cited sources.", markup=False)
            )
            return

        buttons: list[Button] = []
        for index, source in enumerate(sources):
            doc_id, _ = source
            button_id = f"source-{index}"
            self._sources_by_button[button_id] = source
            buttons.append(Button(f"Source {index + 1}: {doc_id}", id=button_id))
        await source_list.mount(*buttons)


def main() -> None:
    """Launch the interactive RAG terminal app."""
    RAGApp().run()


if __name__ == "__main__":
    main()
