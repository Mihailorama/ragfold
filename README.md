# Ragfold

Ragfold combines BM25 and vector search in Python with weighted reciprocal rank fusion (RRF).

```bash
pip install ragfold
```

## Hybrid search with BM25 and vectors

This example requires ragfold 0.2.0 or later. If pip installs 0.1.0, run
`pip install .` from this checkout. The example runs offline without an API key
or model download.

These are toy vectors. Replace `ToyEmbedder()` with a model that implements `encode(texts)`.

```python
import asyncio

from ragfold import EngineRouter
from ragfold.engines import BM25Engine, SentenceTransformersEngine


class ToyEmbedder:
    def encode(self, texts):
        vectors = {
            "bike repair": [1.0, 0.0],
            "Bike rental rates": [0.6, 0.4],
            "Bicycle repair guide for beginners": [0.9, 0.1],
            "Train schedules": [0.0, 1.0],
        }
        return [vectors[text] for text in texts]


async def main():
    dense = SentenceTransformersEngine(model=ToyEmbedder())
    router = EngineRouter([BM25Engine(), dense])
    result = await router.retrieve_hybrid(
        ["Bike rental rates", "Bicycle repair guide for beginners", "Train schedules"],
        "bike repair",
        engines=["bm25", dense.name],
        weights={"bm25": 1.0, dense.name: 2.0},
        top_k=2,
    )
    for hit in result.passages:
        print(hit.rank, hit.text, f"{hit.score:.6f}")


asyncio.run(main())
```

Output

```text
1 Bicycle repair guide for beginners 0.048916
2 Bike rental rates 0.048652
```

BM25 ranks the shorter rental listing first. Cosine search ranks the repair guide first.
Each engine contributes `weight / (60 + rank)` to the final score.
Giving vector search twice the weight puts the guide first.

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![CI](https://github.com/mihailorama/ragfold/actions/workflows/ci.yml/badge.svg)](https://github.com/mihailorama/ragfold/actions/workflows/ci.yml)

Ragfold also lets you compare retrieval and information extraction engines
through one interface. From a source checkout, try the sample corpus.

```bash
pip install -e ".[dev]"
ragfold list-engines
ragfold compare examples/corpus.json examples/queries.json --engines text-rag,bm25 --top-k 3
```

## Engine Comparison

> Research-based estimates from public docs, package metadata, and adapter
> behavior. See [docs/benchmarks.md](docs/benchmarks.md). Costs are estimates,
> not procurement quotes.

| Engine | ragfold | Modality | OCR-free | Type | License | Retrieval method | Rerank | Speed | Cost |
|---|:---:|---|:---:|---|---|---|:---:|---|---|
| `text-rag` | yes | text | yes | local | MIT | lexical TF-IDF | no | fast | free |
| `bm25` | yes | text | yes | local | MIT adapter / optional package license | lexical BM25 | no | fast | free |
| `sentence-transformers` | gated | text | yes | local | Apache-2.0 library, model-dependent | dense single-vector | optional | medium | free infra cost |
| `openai` | gated | text | yes | SaaS | commercial terms | dense single-vector | no | fast | paid tokens |
| `cohere-embed` | gated | text | yes | SaaS | commercial terms | dense single-vector | optional via Cohere Rerank | fast | paid tokens/search |
| `voyage` | gated | text | yes | SaaS | commercial terms | dense single-vector | no | fast | paid tokens |
| `colpali` | gated | visual | yes | local VLM | code/model-dependent | late-interaction | no | slow | free infra cost |
| `colqwen2` | gated | visual | yes | local VLM | code/model-dependent | late-interaction | no | slow | free infra cost |
| `pixelrag` | gated | visual | yes | local/VLM | research/model-dependent | visual embedding | no | slow | free infra cost |
| `dse` | gated | visual | yes | local | research/model-dependent | screenshot embedding | no | medium | free infra cost |
| `wemm` | gated | multimodal | yes | local VLM | Apache-2.0 | dense single-vector (Matryoshka) | no | slow | free infra cost |
| `lightrag` | gated | text | yes | local/framework | MIT | graph-hybrid RAG | framework-dependent | medium | infra/provider-dependent |
| `rag-anything` | gated | multimodal | no | local/VLM framework | MIT | multimodal document RAG | framework-dependent | slow | infra/provider-dependent |
| `agentic-file-search` | gated | text/documents | no | SaaS/agentic | project-dependent | agentic file search | no | slow | paid tokens |
| `llamaindex` | gated | text | yes | framework | framework-dependent | framework retriever | framework-dependent | varies | varies |
| `haystack` | gated | text | yes | framework | framework-dependent | framework retriever | framework-dependent | varies | varies |
| `txtai` | gated | text | yes | framework | framework-dependent | framework retriever | framework-dependent | varies | varies |

`text-rag` and `bm25` run in the base install. Other engines may require
an extra, credentials or a model you supply. The example above passes a
model directly to `SentenceTransformersEngine`, so it needs no extra.

## How to Choose

| Situation | Start with |
|---|---|
| Need a no-dependency baseline for CI or unit tests | `text-rag` |
| Keyword-heavy corpora, legal clauses, IDs, exact phrases | `bm25` |
| Semantic text retrieval on local hardware | `sentence-transformers` |
| Managed embeddings with low operational overhead | `openai`, `cohere-embed`, or `voyage` |
| Need reranking after first-stage retrieval | Cross-encoder or Cohere Rerank adapters |
| PDFs where layout matters and OCR should be avoided | `colpali` or `colqwen2` |
| Screenshot/page-image retrieval experiments | `pixelrag` or `dse` |
| Unified text + image + video + visual-document retrieval in one space, with truncatable (Matryoshka) dimensions | `wemm` |
| Graph/hybrid RAG experiment from the LightRAG family | `lightrag` |
| Multimodal document RAG over text, images, tables, equations | `rag-anything` |
| Dynamic file exploration with citations instead of pre-built vectors | `agentic-file-search` |
| Combine keyword + semantic rankings without tuning score scales | `EngineRouter.retrieve_hybrid([...])` (Reciprocal Rank Fusion) |
| Better chunks before retrieval | `RecursiveChunker` or `AdaptiveChunker` |
| Compress retrieved passages before sending to an LLM | `NoopCompressor` or `HeadroomCompressor` |
| Already invested in a RAG framework | `llamaindex`, `haystack`, or `txtai` |
| Need persistent vector search | `ragfold.stores.PgVectorStore` on your PostgreSQL connection |

## Why Ragfold

| Challenge | Without Ragfold | With Ragfold |
|---|---|---|
| Try a new retriever | Rewrite indexing and result parsing | Swap an engine name |
| Keep CI light | Mock the whole RAG layer | Core lexical engines run offline |
| Compare quality | Build ad hoc notebooks | `ragfold compare` gives a Markdown report |
| Track costs | Token math lives in spreadsheets | Reports include token-cost columns |
| Handle missing extras | Import failures crash sweeps | Unavailable engines list and skip cleanly |
| Batch queries | Write concurrency glue | `EngineRouter.process_batch(..., concurrency=N)` |

## Install Extras

| Extra | Installs | Use when |
|---|---|---|
| `bm25` | `rank-bm25` | You want the external BM25 implementation instead of pure Python fallback |
| `sentence-transformers` | local embedding/reranking stack | You can download/load local models |
| `openai` | OpenAI SDK | You have `OPENAI_API_KEY` and want OpenAI embeddings |
| `cohere` | Cohere SDK | You have `COHERE_API_KEY` for Embed/Rerank |
| `voyage` | Voyage AI SDK | You have `VOYAGE_API_KEY` |
| `colpali`, `colqwen2` | ColPali engine stack | You can run visual document retrievers |
| `wemm` | torch + transformers + pillow | You want the WeMM-Embedding unified multimodal embedder (Apache-2.0, weights from Hugging Face) |
| `lightrag` | LightRAG package | You want HKUDS LightRAG as a gated framework retriever |
| `rag-anything` | RAG-Anything package | You want multimodal document RAG experiments |
| `headroom` | Headroom compression package | You want context compression after retrieval |
| `cocoindex` | CocoIndex package | You want incremental indexing/corpus preparation |
| `faiss`, `qdrant`, `chroma` | vector-store clients | You need persistent or accelerated vector search |
| `pgvector` | Empty compatibility extra | Supply an asyncpg-compatible connection and a [pgvector table](docs/tasks/PGVECTOR_STORE.md) |
| `llamaindex`, `haystack`, `txtai` | framework clients | You want thin wrappers over existing retrievers |
| `mcp` | MCP SDK | You want to expose ragfold to AI agents over the Model Context Protocol (`ragfold-mcp`) |
| `dev` | pytest, ruff, mypy | Local development and CI |

The deprecated extras `pixelrag`, `dse`, `adaptive-chunking`, `agentic-file-search`,
`evaluation` and `promptfoo` install nothing and remain available for one release.
Install any external tools separately. Promptfoo export is built in.

Examples:

```bash
pip install ragfold
pip install "ragfold[bm25,sentence-transformers,faiss]"
pip install "ragfold[openai,cohere,voyage]"
pip install "ragfold[lightrag,rag-anything,headroom]"
```

## Python API

See the [API stability and deprecation policy](docs/api-stability.md) for supported imports.

```python
import asyncio

from ragfold import EngineRouter
from ragfold.engines.bm25 import BM25Engine
from ragfold.engines.text_rag import TextRagEngine


async def main():
    corpus = [
        {"id": "policy", "text": "Refunds are available for 30 days."},
        {"id": "security", "text": "Accounts require multi-factor authentication."},
    ]
    router = EngineRouter([BM25Engine(), TextRagEngine()])

    result = await router.retrieve(corpus, "refund policy", engine_hint="bm25", top_k=1)
    print(result.passages[0].document_id)

    comparison = await router.compare(
        corpus,
        [{"id": "q1", "query": "refund policy", "relevant_ids": ["policy"]}],
        top_k=1,
    )
    print(comparison.keys())

    # Hybrid retrieval: run several engines and merge their rankings with
    # Reciprocal Rank Fusion (RRF). Fuses ranks, not raw scores, so lexical and
    # dense engines combine without score calibration.
    hybrid = await router.retrieve_hybrid(
        corpus, "refund policy", engines=["bm25", "text-rag"], top_k=1
    )
    print(hybrid.engine_name)  # rrf(bm25,text-rag)
    print(hybrid.passages[0].metadata["fusion"])  # per-engine contribution breakdown

    # Bias the fusion per engine, or learn the weights from a labelled set.
    from ragfold import tune_rrf_weights

    weighted = await router.retrieve_hybrid(
        corpus, "refund policy", engines=["bm25", "text-rag"], weights={"bm25": 2.0}
    )
    print(weighted.metadata["fusion"]["weights"])  # {'bm25': 2.0, 'text-rag': 1.0}

    tuned = await tune_rrf_weights(
        router,
        corpus,
        [{"id": "q1", "query": "refund policy", "relevant_ids": ["policy"]}],
        engines=["bm25", "text-rag"],
        top_k=1,
    )
    print(tuned.weights, tuned.score)  # best per-engine weights + mean nDCG


asyncio.run(main())
```

Optional LightRAG runtime, with provider/model functions configured by the
caller:

```python
from lightrag.llm.openai import gpt_4o_mini_complete, openai_embed

from ragfold.engines.github_rag import LightRAGEngine


engine = LightRAGEngine(
    working_dir="./rag_storage",
    llm_model_func=gpt_4o_mini_complete,
    embedding_func=openai_embed,
)
```

## PostgreSQL and pgvector

`ragfold.stores.PgVectorStore` can upsert and delete chunks, look up chunk hashes
and search by vector or text. Its `search_hybrid` method combines pgvector cosine
search and PostgreSQL full-text search (`ts_rank_cd`) with weighted RRF in one SQL query.

Supply an asyncpg-compatible connection and a `PgVectorTable` that describes
an existing table in PostgreSQL with pgvector enabled. Provide embeddings that
match the table's vector dimension. You manage migrations, transactions and
row-level security. The `pgvector` extra installs no driver.
See the [store contract](docs/tasks/PGVECTOR_STORE.md) and
[hybrid query](docs/tasks/PGVECTOR_HYBRID_SEARCH.md).

## CLI

```bash
ragfold list-engines
ragfold compare examples/corpus.json examples/queries.json --engines text-rag,bm25 --top-k 1
ragfold bench examples --engines text-rag,bm25
ragfold hybrid examples/corpus.json "refund policy" --engines bm25,text-rag --top-k 5
ragfold hybrid examples/corpus.json "refund policy" --engines bm25,text-rag --weights bm25=2,text-rag=1
```

`corpus.json` is a list of objects with `id` and `text`. `queries.json` is a list
of objects with `id`, `query`, `relevant_ids`, and optional `answers`.

## MCP

The same capabilities are exposed to AI agents over the Model Context Protocol.
Install the extra and run the stdio server:

```bash
pip install "ragfold[mcp]"
ragfold-mcp
```

Tools: `ragfold_list_engines`, `ragfold_retrieve`, `ragfold_hybrid_search`
(Reciprocal Rank Fusion, with optional per-engine `weights`), and
`ragfold_compare`. Every retrieval surface - API, CLI, MCP - shares one router
and one fusion implementation.

## Evaluation

Ragfold reports retrieval and answer metrics using the same convention as
docfold: predicted value first, reference value second, and higher is better.

| Metric | What it measures |
|---|---|
| Recall@k | Share of gold documents found in top-k |
| Precision@k | Share of top-k results that are gold |
| Hit@k | Whether any gold document appears in top-k |
| MRR | Reciprocal rank of first relevant result |
| nDCG@k | Ranking quality with early hits rewarded |
| MAP | Mean average precision over queries |
| Answer EM/F1 | End-to-end exact match and token overlap when gold answers exist |
| Token cost | Provider-reported or adapter-estimated cost, reported separately |

Reference-free faithfulness is intentionally a gated `slow` hook because it
requires an LLM judge.

## Pipeline Stages

`EngineRouter` can apply optional lifecycle stages consistently across
`retrieve()`, `compare()`, and `process_batch()`:

```python
from ragfold import EngineRouter
from ragfold.compression import NoopCompressor
from ragfold.engines.text_rag import TextRagEngine
from ragfold.preprocessing import RecursiveChunker

router = EngineRouter(
    [TextRagEngine()],
    chunker=RecursiveChunker(chunk_size=300, chunk_overlap=50),
    compressor=NoopCompressor(),
)
```

Heavy integrations such as `AdaptiveChunker` and `HeadroomCompressor` stay gated
behind optional extras and injected runtime objects.

## Architecture

```
Corpus + Queries
      |
      v
EngineRouter  -- optional reranker --> RetrievalResult / RagAnswer
      |
      +-- lexical: text-rag, bm25
      +-- dense: sentence-transformers, OpenAI, Cohere, Voyage
      +-- visual: ColPali, ColQwen2, PixelRAG, DSE
      +-- github RAG forks: LightRAG, RAG-Anything, agentic-file-search
      +-- framework: LlamaIndex, Haystack, txtai
      +-- vector stores: in-memory, FAISS, Qdrant, Chroma, pgvector
      +-- stages: chunkers, indexers, context compressors, eval exporters
```

## Built by

Ragfold is built by [AI Agent Labs](https://aiagentlbs.com/tools/ragfold), together with the other -fold tools: [docfold](https://docfold.xyz/), [Scrapefold](https://scrapefold.com/), [Enrichfold](https://enrichfold.com/) and [Extractfold](https://datatera.ai/extractfold). See [all our tools](https://aiagentlbs.com/tools).

## Development

```bash
pip install -e ".[dev]"
pytest -m "not slow"
```

All heavy/cloud/GPU/model tests must be marked `slow` and must not run in the
default CI path.
