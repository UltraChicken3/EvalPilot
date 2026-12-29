# EvalPilot

**Agentic RAG for machine learning experiment analysis**

EvalPilot is a Python assistant that combines technical documentation retrieval with deterministic analysis of recorded ML experiments. It answers questions about classification metrics, compares model configurations and selects previously evaluated decision thresholds using natural-language requests.

Unlike a documentation-only chatbot, it can retrieve supporting evidence and execute analytical tools within the same LangGraph workflow.

## Features

- Header-aware document chunking and context-enriched search text.
- BM25 lexical search, Sentence Transformer embeddings and FAISS dense search, combined using Reciprocal Rank Fusion (RRF).
- Standalone grounded RAG baseline and a Gemini-powered agent with seven callable tools.
- Experiment ranking, compatible-split comparisons and constrained threshold selection.
- Persistent chunk identifiers, citation validation, tool error handling and bounded graph execution.
- Separate retrieval, generation, agent and targeted regression evaluations.

## Architecture

```mermaid
flowchart TD
    D[scikit-learn documentation] --> I[Extract and normalize]
    I --> C[Header-aware chunking]
    C --> B[BM25]
    C --> F[Sentence Transformers and FAISS]
    B --> H[RRF hybrid retrieval]
    F --> H
    N[PaySim notebooks] --> E[Extract experiment records]
    E --> S[ExperimentStore]
    S --> A[ExperimentAnalytics]
    H --> T[LangChain tools]
    S --> T
    A --> T
    Q[User question] --> G[Gemini agent node]
    G --> R{Tool calls?}
    R -->|Yes| X[ToolNode]
    T --> X
    X -->|Tool messages| G
    R -->|No| V[Final answer and citation validation]
    H --> P[Standalone RAG baseline]
```

The graph maintains message state and returns tool outputs to the model until it produces a final answer or reaches the execution limit. The model selects actions; Python performs the analytical calculations. Citation validation checks whether referenced chunk IDs were actually retrieved, not whether every claim is supported.

## Data

| Source | Contents |
|---|---|
| scikit-learn documentation | 10 documents, 258 chunks covering classification metrics and threshold tuning |
| PaySim experiment records | 7 saved Logistic Regression and XGBoost experiments |
| Threshold sweeps | 20 previously evaluated threshold records |

Experiment records retain notebook and cell provenance, evaluation split, configuration, metrics and confusion matrices. The assistant analyzes existing results rather than training new models or evaluating unseen thresholds. Documentation source URLs are recorded in the corpus manifest and chunk metadata.

## Agent tools

| Tool | Function |
|---|---|
| `list_experiments` | Discover recorded experiments, optionally by split |
| `get_experiment` | Retrieve an experiment and its metrics |
| `compare_experiments` | Calculate metric differences for compatible records |
| `rank_experiments` | Rank experiments by a selected metric |
| `analyze_thresholds` | Summarize recorded sweeps and metric maxima |
| `find_threshold` | Maximize a metric subject to minimum precision and recall |
| `retrieve_knowledge` | Return documentation chunks and source metadata |

## Technology stack

Python, requests, Beautiful Soup, markdownify, LangChain text splitters, Transformers, Sentence Transformers, rank-bm25, NumPy, FAISS, Gemini, LangChain and LangGraph.

## Getting started

Development used Python 3.13 on Windows. A clean installation on other platforms has not been verified.

From the repository root (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `GOOGLE_API_KEY` in `.env` to your own Gemini API key. The evaluated model was `gemini-3.5-flash-lite`. Model access and API quotas depend on your account. The first run may download the embedding model; subsequent queries reuse the initialized retrievers within the process.

```powershell
python main.py
```

Type `exit` to quit. The prepared corpus and experiment JSON files are included, so model training and document ingestion are not required for normal use. `requirements-lock.txt` records the development environment's package versions; it is an environment snapshot rather than a portable lockfile.

### Example questions

- What is weighted precision?
- Which experiment achieved the highest validation recall?
- Compare xgb_baseline and xgb_weight_10.
- Find the threshold for xgb_weight_100 that maximizes recall while maintaining at least 80% precision.
- Why does xgb_hour_tuned have a high ROC-AUC but relatively low recall?
- Find a threshold for xgb_weight_100 achieving at least 95% precision.

For the fourth question, the best recorded validation threshold is 0.8, with precision 84.16% and recall 14.91%. For the last question, no recorded threshold satisfies the constraint.

## Evaluation

### Retrieval benchmark

Twenty answerable queries with content-based relevance annotations were used to compare retrieval strategies. Three additional out-of-domain questions were excluded from retrieval metrics. Hit Rate measures whether any annotated relevant chunk is returned; Recall measures coverage of annotated relevant chunks; MRR measures the rank of the first relevant chunk.

| Metric | BM25 | Dense | Hybrid |
|---|---:|---:|---:|
| Hit Rate@1 | 35% | 60% | 55% |
| Hit Rate@3 | 60% | 80% | 85% |
| Hit Rate@5 | 70% | 85% | 85% |
| Recall@5 | 36.60% | 45.88% | 47.01% |
| MRR@5 | 0.4892 | 0.7017 | 0.6750 |
| Mean retrieval latency | 2.17 ms | 14.32 ms | 16.07 ms |

Hybrid retrieval improved Hit Rate@5 by 15 percentage points over BM25 and achieved the highest annotated Recall@5. Dense retrieval achieved the best MRR@5 and found relevant evidence for all nine new questions. Hybrid retrieval is therefore a coverage-oriented choice, not a universal winner. Timings exclude initialization.

### Generation and agent benchmarks

| Metric | Standalone RAG | Agent (original prompt) |
|---|---:|---:|
| Diagnostic questions | 10 | 13 |
| Mean rubric correctness | 68.75% (8 answerable) | 84.62% (13, including abstention) |
| Fully successful agent tasks | N/A | 10/13 (76.92%) |
| Appropriate tool selection | N/A | 12/12 tool-dependent tasks |
| Citation validity | 100% | 100% |
| Out-of-domain abstention | 2/2 | 0/1 |
| Mean end-to-end latency | ~1.27 s | ~9.91 s |

Correctness was manually assessed using scores of 0, 0.5 and 1. Citation validity measures existence of cited references, not factual support. The question sets and denominators differ, so their overall scores and latencies are not directly comparable.

On three identical answerable development questions, mean correctness increased from 66.67% for standalone RAG to 100% for the agent. Query reformulation and iterative retrieval helped recover missing evidence. This small diagnostic comparison is not evidence of general superiority.

### Failure analysis and regression testing

| Identified failure | Targeted updated-prompt result |
|---|---|
| Incorrect conversion of recall improvement into detected cases | Correctly reported 13 additional cases |
| Incorrect recall formula | Formula corrected; citation omission and overgeneralization remained |
| Out-of-domain answer without evidence | Correctly abstained |

Mean correctness on these three targeted cases increased from 33.33% to 83.33%. The original 13-question benchmark was not rerun after prompt changes. These results must not be interpreted as an updated overall task success rate.

### Reproducing evaluations

Run from the repository root:

```powershell
python -m src.evaluation.retrieval_eval
python -m src.evaluation.rag_eval
python -m src.evaluation.agent_eval
python -m src.evaluation.agent_regression
```

Retrieval evaluation is offline once the embedding model is available. Generation and agent evaluation require Gemini access. The generation scripts resume from saved results; archive or move existing output files before starting a fresh run. Preserve the original prompt/configuration when reproducing baseline agent results; the current prompt includes targeted reliability improvements. Benchmark datasets, traces and results are under `data/evaluation/`.

## Limitations and future work

- Small diagnostic benchmarks, partly composed of development questions, and non-exhaustive relevance annotations.
- Manual answer scoring is subjective; citation existence does not guarantee claim-level grounding.
- The LLM can misstate numerical results or formulas despite correct tool outputs.
- Scope enforcement is prompt-based rather than a deterministic guardrail.
- Threshold optimization is limited to recorded values; experiment compatibility checks do not establish identical dataset versions or exact split identities.
- Indexes are built at startup; persistent indexes, reranking and more efficient experiment discovery are potential extensions.
- Future work includes larger held-out benchmarks, numerical verification, citation enforcement and stronger domain routing.

## Repository structure

```text
main.py                    # Interactive CLI
requirements.txt           # Direct dependencies
requirements-lock.txt      # Development environment snapshot
src/
  ingestion/               # Extraction, normalization, chunking
  retrieval/               # BM25, dense and hybrid retrieval
  rag/                     # Standalone RAG pipeline
  experiments/             # Record extraction, storage and analytics
  agent/                   # Graph, tools and citation validation
  evaluation/              # Benchmark and regression scripts
data/
  corpus_manifest.json     # Documentation provenance
  documents.jsonl          # Normalized documents
  chunks.jsonl             # Searchable knowledge chunks
  processed/documentation/ # Markdown corpus
  experiments/             # Saved experiment and threshold records
  evaluation/              # Evaluation datasets and results
```

## Attribution

The knowledge corpus is derived from scikit-learn documentation. Experiment records are derived from prior PaySim fraud detection notebooks. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for source attribution and licensing information. EvalPilot is an independent project and is not endorsed by the upstream projects.
