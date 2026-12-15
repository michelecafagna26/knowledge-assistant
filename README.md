# Langchain Knowledge Assistant

## Summary

This report compares retrieval quality on the LangChain subset of the FreshStack
October 2024 data. The corpus contains 49,514 chunks.

The validation results cover 162 queries. A held-out test split of 41 queries.

The final system develops along 3 steps:
1) Dense retrieval
2) Reranking
3) Generation

The final configuration, is the result of extensive experimentation with a variety of retrieval methods and embedding models. Each design choice is documented and grounded in experimental observations and results. In addition, we introduce a guardrail mechanism that routes each query according to its scope.

## Interactive RAG CLI

Install the dependencies

```bash
uv sync
```

The CLI requires `data/corpus.parquet` for document text and
`results/faiss_indexes/cohere.index` for retrieval; both must be present at
these paths.

**Please download them from the link provided by email**


From the repository root, set `COHERE_API_KEY` for retrieval and
`OPENAI_API_KEY` for reranking and answer generation, then launch the terminal
app:

```bash
uv run python cli.py
```

Enter a LangChain question to retrieve and rerank context and generate a
grounded answer. The multiline question box grows with its content; select
**Ask** to submit. An elapsed-time timer runs until the query finishes. A
Decisions API guardrail rejects queries outside the LangChain ecosystem before
retrieval. Select a cited source in the right-hand panel to inspect its corpus
text. Press `Ctrl+Q` to exit.

![CLI](results/imgs/cli.png)

---

# Evaluation Report

## Dataset and method

- Corpus: 49,514 document chunks, drawn from LangChain documentation and code.
- Queries: 203 queries with correct answer and supporting document chunks.

We briefly analyse the dataset, computings statistics related to number tokens for query and document chunks and number of relevant chunk per query.
These numbers will be usedfull to take informed technical decisions later on.

We use a val/test split of 80/20 on the query set, namely we use 162 for val and 41 for test.

Tokens are the primary unit to measure query and document chunks lenghts (using tiktoen  `cl100k_base` tokenizer).

We observe that queries have an average length of 460 tokens (standard deviation 539; maximum 3,631)
The document chunks account for 1,060 tokens in average (standard deviation 745; maximum 2,039)

For the full statistics see [1.analysis.ipynb](1.analysis.ipynb)


## 1) Retrieval

We test 3 different approaches:

- **Sparse Retrieval, BM25**
- **Dense Retrieval, Embeddings** (OpenAI and Cohere)
- **Hybrid**, namely the combination of sparse and dense, leveraging  **Reciprocal Rank Fusion**.

The experiments are run with `embed-v5.0-fast` from Cohere and OpenAI
`text-embedding-3-small`, used via faiss-cpu. 

The choice for smaller models is primarily driven by costs (the estimated cost to process the whole corpus with `text-embedding-3-large` was $80).

Retrieval is evaluated at k = 5, 10, 20, 50, 100, 150, and 200.

Two Reciprocal Rank Fusion variants combine BM25 with each embedding ranking.
They use only the input ranks, take candidates from each method's top-200 list,
and use the conventional RRF constant 60.

We evaluate the 5 setups on the following metrics:

- **Recall@k**: fraction of judged relevant IDs retrieved in the top k.
- **MRR@k**: mean reciprocal rank of the first relevant result, with zero for
  queries without a hit.
- **MAP@k**: mean average precision truncated at k; each query's AP is
  normalized by `min(number of relevant IDs, k)`.

*nDCG* is excluded as as no graded ranking is available in the gold data.

Below you can see the final results of all the configurations across different cutoffs.

![BM25, OpenAI, Cohere, and RRF validation metrics](results/imgs/rrf_method_comparison_val.png)

RRF can sometimes outperform sparse and dense retrieval used separately. This is the case for RRF-OpenAI, which outperforms both of its counterparts. However, that's not the case for Cohere embeddings. As shown in the figure, the **best configuration across all metrics is Cohere embeddings** used in isolation, in fact in this setup combining BM25 predictions did not pushed the higher the performance.

**Open weights models**

Other models have been take into account, however they have been discarded for the following reasons:
- `sentence-transformers/all-mpnet-base-v2`, good general purpose fast model; discarded as it is trained on a max input sequence of 128 tokens and truncates the inputs at 384 tokens, which is far lower than the average query and document chunk lengths.
- `google/gemma-300M`, powerful modern small embedding model, however slow processing, on my hardware. The approximate processing time for the whole corpus was ~4h on an NVIDIA GeForce RTX 4060 with 7GB VRAM. Therefore it's been discarder primarily for practical reasons.

### Complete retrieval results at k = 100

From the previous results we observe that the recall is monotic across k. However if we look the marginal improvement, we observe that it reaches its peak at 100 to then slowly dicrease.
This suggest that increasing topk we gains progressively less recall.
Based on the results below we fix the optimal cuttoff for reranking at k=100. This works as good trade-off between recall increments and reranking sample size

All rows below use the full 162-query validation set.

| Method | Recall@100 | MRR@100 | MAP@100 |
| --- | ---: | ---: | ---: |
| BM25 | 0.3463 | 0.3634 | 0.1157 |
| OpenAI embeddings | 0.3401 | 0.2961 | 0.0939 |
| Cohere embeddings | **0.5203** | **0.5093** | **0.1829** |
| BM25 + OpenAI RRF | 0.4343 | 0.3644 | 0.1307 |
| BM25 + Cohere RRF | 0.5153 | 0.4760 | 0.1755 |

For the full results see [5.rrf.ipynb](5.rrf.ipynb.ipynb)

## 2) OpenAI Decisions Reranking results

We decide to operate reranking with a decision model rather than tipical LLM reranker. Decision models are more efficent, still retaining the same capability of their generative counterpars, producing a much higher througput, which keeps the end2end system overhead low. Morever, it naturaly adapts to the ranking problem when formulated as a multi-class classification task.

The Decisions API reranker scores each Cohere top-100 candidate with ordered
levels: 

- 0 (not relevant),
- 1 (somewhat relevant),
- 2 (relevant). 

The returned score is probability-weighted and may be fractional. The run is complete for
all 162 validation queries and scores 100 candidates per query.
The decision model returns confidence scores, therefore also test adjusting the predictions by resetting  decisions with confidence below **0.5** to score zero, before resorting. We called these predictions `llm_rerank_calibrated`.

The table compares Cohere, the uncalibrated Decisions reranker, and
`llm_rerank_calibrated`. Changes are relative to Cohere.

| k | Metric | Cohere | Decisions reranked | Calibrated (0.5) | Δ reranked | Δ calibrated |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 5 | Recall | 0.1568 | **0.2005** | 0.1898 | +0.0437 | +0.0331 |
| 5 | MRR | 0.4862 | 0.5650 | **0.5730** | +0.0788 | +0.0868 |
| 5 | MAP | 0.2114 | **0.2460** | 0.2375 | +0.0346 | +0.0261 |
| 10 | Recall | 0.2259 | **0.2918** | 0.2512 | +0.0659 | +0.0253 |
| 10 | MRR | 0.4997 | 0.5765 | **0.5812** | +0.0768 | +0.0814 |
| 10 | MAP | 0.1721 | **0.2169** | 0.1971 | +0.0448 | +0.0250 |
| 20 | Recall | 0.3008 | **0.3684** | 0.3108 | +0.0676 | +0.0100 |
| 20 | MRR | 0.5073 | 0.5797 | **0.5835** | +0.0724 | +0.0761 |
| 20 | MAP | 0.1614 | **0.2120** | 0.1883 | +0.0506 | +0.0269 |
| 50 | Recall | 0.4110 | **0.4736** | 0.3876 | +0.0626 | -0.0234 |
| 50 | MRR | 0.5087 | 0.5808 | **0.5850** | +0.0720 | +0.0763 |
| 50 | MAP | 0.1738 | **0.2264** | 0.1970 | +0.0526 | +0.0232 |
| 100 | Recall | 0.5203 | 0.5203 | 0.5203 | +0.0000 | +0.0000 |
| 100 | MRR | 0.5093 | 0.5808 | **0.5854** | +0.0716 | +0.0762 |
| 100 | MAP | 0.1829 | **0.2319** | 0.2067 | +0.0490 | +0.0238 |

At k=100, recall is unchanged because reranking keeps the candidate set.
The uncalibrated reranker improves recall through k=50 and improves MRR and MAP
at every cutoff. Calibration yields higher MRR than uncalibrated reranking at
all five cutoffs, but lower MAP at all five and lower recall at k=5 through 50;
at k=50, calibrated recall (0.3876) is below Cohere (0.4110). 

All in all, we observe calibration produces a degradation in performance, therefore the winning configuratin is the uncalibrated reranked setup.

*Note: We show calibrated results only for the threshold 0.5 However we testeed the calibrated prediction in the range 0.2-0.7, with 0.1 step. All the configurations underperformed the uncalibrated setting*.

![Cohere versus Decisions retrieval metrics by top-k](results/imgs/llm_reranking_metrics_topk_val.png)

For the full results see [6.llm_reranking.ipynb](6.llm_reranking.ipynb)

### Held-out test split: Decisions reranked

We validate the benefit of reranking agains the retrieved result on the 41 held-out queries confirming the results obtained in the validation set.


| k | Recall val | Recall test | MRR val | MRR test | MAP val | MAP test |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 0.2005 | 0.1813 | 0.5650 | 0.5793 | 0.2460 | 0.2621 |
| 10 | 0.2918 | 0.2667 | 0.5765 | 0.5860 | 0.2169 | 0.2145 |
| 20 | 0.3684 | 0.3730 | 0.5797 | 0.5912 | 0.2120 | 0.2090 |
| 50 | 0.4736 | 0.5042 | 0.5808 | 0.5918 | 0.2264 | 0.2275 |
| 100 | 0.5203 | 0.5446 | 0.5808 | 0.5922 | 0.2319 | 0.2319 |

![Decisions reranked metrics on validation vs test](results/imgs/llm_reranking_test_vs_val.png)

Test Recall is higher than validation at k=20, 50, and 100, and test MRR is
higher at every cutoff. MAP is higher at k=5 and 50, lower at k=10 and 20,
and effectively equal at k=100. The test set is small, so these results should
be interpreted as a held-out estimate rather than a precise performance
guarantee.

For the full results see [7.llm_reranking_test.ipynb](7.llm_reranking_test.ipynb)

**Open weights models**

We also experiment with `Alibaba-NLP/gte-reranker-modernbert-base` CrossEncoder. However also in this case the speed was below an acceptable range and we decided to keep the faster decision model.


## RAG answer and citation evaluation (test split)

The prompt of the generator has been tuned on the validation, then we proceed to test.

We generate answers using `gpt-6-luna` as generator. The model takes as input the top50 reranked document chunks.
The agent produces a cited answer along with a flag `has_enough_information`, which is the agent's own assessment;
and the list of `doc_id` cited.
If the agent cites a document outside the supplied context, the generation script
returns an insufficient-information response with no cited documents.

When the information is insufficient or partial the agent in instructed to returns an insufficient-information response with no cited documents.
 

We evaluate the results measuring the following metrics

- **Answer equivalence** (LLM-as-judjge): *is the generated answer equivalent to the gold?*
- **Citation support** (LLM-as-judjge): *do the cited sources support the generated answer?*
- **Cited-document membership**: *is at least  one of the cited sources present in the list of gold list of relevant chunks?* 


| Measure | Result |
| --- | ---: |
| Agent marked enough information | 31/41 (97.6%) |
| Answer equivalent to gold: yes | 26/41 (61.0%) |
| Answer somewhat equivalent | 4/41 (34.1%) |
| Answer not equivalent | 11/41 (4.9%) |
| Queries with at least one relevant citation | 23/41 (53.7%) |
| Cited document IDs in `relevant_ids` | 23/41 (57.5%) |

The citation-support judge rated the 41 cited chunks as **yes** for 31,
**somewhat** for 4, and **no** for 11.

Below we can see how the labels are distributed across the results.

![RAG test answer quality and citation metrics](results/imgs/rag_evaluation_test.png)

Interestingly, despite the large number of equivalent and somewhat equivalent answers, almost half of the answers does not seem to have a relevant citation.
Let's analysie more in depth how the two metrics interact with each other in the flow diagram below.

![RAG answer-equivalence and relevant-citation Sankey diagram](results/imgs/rag_citation_vs_equivalence_sankey.png)

A significant number of irrelevant citations are associated to equivalent answers, while the rest is predominantly linked to somewhat relevant and not equivalent answers.
After manual inspection, we observed that in the cases of equivalent answers with irrelevant citations, the cited source is typically part of the right document, but points to another chunk, while in the other cases the citation seems belonging to different sources.

Not equivalent answers are associated to the default answer provided with insufficient information. This reflect the conservative behavior induced in the model via prompting. As a consequence we also observe cases were decides not to answer though having relevant citations in context. This should be investigated further.


However, we should note that these are automated judge results on 41 queries, not a human-reviewed quality
assessment. The sufficiency flag is self-reported by the answer agent, while
the judge ratings may vary by model and rubric.

For the full results see [8.rag.ipynb](8.rag.ipynb)

## Examples

See some examples here: [Examples.md](Examples.md)

More all examples computed on the test set see: `results/rag_evaluation_test.parquet`

## Final Architecture

Below we show a schema of the end2end architecture of the Langchain assistant.

We gate the system with another decision model which acts as **guardrail** to quickly catch out-of-scope questions and preventing wasteful computation. At the bottom of the schema, there's an estimate of the execution required by each component. The slowest component is the LLM which generates the final answer, while the rest of the pipeline can be run in 1-2 seconds. This also motivates the the choice for the final number of document passed to the LLM context after reranking, which is set to 50.
This choice has been made taking into account, the context size consumed by the document chunks (estimated 1k tokens in average), average number of relevant documents per query (~ 30) in relation to LLM latency.

The end2end latency of the system is ~8-10 seconds in average. However with long queries we observed execution times going up to ~20 secs.

![Final architecture](results/imgs/rag_architecture.png)


## Other experiments and limitations

- RAG answer correctness and citation support are measured on the 41-query
  test split using automated LLM judges and exact citation-ID matching. These
  results have not been independently reviewed by human evaluators.
- The LLM tend to cite few document chunks (1 or 2), this is in contrast to the number of relevant chunks in the test set. 
Therefore it requires further investigation
- Validation results have informed development and should be treated as
  development results.
- The self-check performed by the generator (`has_enough_information`) does not seem to aslway align with the presence of relevant information.

## Reproducing the results

From the repository root:

```bash
uv sync
uv run jupyter lab
```

Regenerate embeddings with the provider scripts (requires the relevant
`COHERE_API_KEY` and/or `OPENAI_API_KEY`):

```bash
uv run python scripts/embed_cohere.py --type corpus
uv run python scripts/embed_cohere.py --type query
uv run python scripts/embed_openai.py --type corpus
uv run python scripts/embed_openai.py --type query
```

Then run `bm25.ipynb`, `embed_cohere.ipynb`, and `embed_openai.ipynb` to
reproduce the retrieval baselines, followed by `rrf.ipynb` for fusion results.
These notebooks use the saved embedding arrays in `data/embeddings/`.

To reproduce the Decisions reranking comparison, set `OPENAI_API_KEY` in the
notebook environment and run the cells in `llm_reranking.ipynb`. It saves
completed query rankings after each request so an interrupted run can resume,
including Decisions confidence values needed by `llm_rerank_calibrated`, then
writes the aggregate metrics and comparison plot.

To evaluate the held-out test split, set `OPENAI_API_KEY` and run
`llm_reranking_test.ipynb`. It validates the saved Cohere FAISS index, retrieves
test candidates, caches completed Decisions rankings, and compares only the
uncalibrated reranker against its validation metrics.

## Run the RAG evaluation

To generate RAG answers for the held-out test split, set `OPENAI_API_KEY` and
run the test-answer generator:

```bash
uv run python scripts/generate_rag_test.py
```

The generator reads `results/llm_reranked_cohere_top100_test_with_confidence.parquet`,
joins it with the test queries and corpus, and writes
`results/rag_answers_test.parquet`. It uses the top 50 reranked non-`NR`
documents as context and validates that every cited document was supplied.
The reranked input, query, corpus, output, top-k count, and maximum
concurrency can be overridden with CLI options.

Then evaluate the answers with:

```bash
uv run python scripts/evaluate_rag.py \
  --answers results/rag_answers_test.parquet \
  --queries data/queries_test.parquet \
  --corpus data/corpus.parquet \
  --output results/rag_evaluation_test.parquet
```

The script compares each generated answer with its gold answer and judges
whether each cited chunk supports that answer, both on a `yes` / `somewhat` /
`no` scale. It also checks cited document IDs against the query's relevant IDs,
reporting per-query citation precision and whether any citation is relevant.
The test metrics and plots above are saved in
`results/rag_evaluation_test.parquet`. Input and output paths, model, and
maximum judge-request concurrency can be overridden with CLI options;
concurrency defaults to 50.


## Results artifacts

- Retrieval metrics: `results/bm25_metrics_val.parquet`,
  `results/openai_metrics_val.parquet`, and `results/cohere_metrics_val.parquet`.
- RRF metrics: `results/rrf_openai_metrics_val.parquet`,
  `results/rrf_cohere_metrics_val.parquet`, and
  `results/rrf_method_comparison_val.parquet`.
- Plots: `results/imgs/`.
- Decisions rankings and metrics:
  `results/llm_reranked_cohere_top100_val_with_confidence.parquet` and
  `results/llm_reranked_metrics_topk_val.parquet`.
- Test Decisions rankings, metrics, and comparison plot:
  `results/llm_reranked_cohere_top100_test_with_confidence.parquet`,
  `results/llm_reranked_metrics_topk_test.parquet`, and
  `results/imgs/llm_reranking_test_vs_val.png`.
- RAG test answers and evaluations:
  `results/rag_answers_test.parquet` and
  `results/rag_evaluation_test.parquet`.
- RAG evaluation plots:
  `results/imgs/rag_evaluation_test.png` and
  `results/imgs/rag_citation_vs_equivalence_sankey.png`.
