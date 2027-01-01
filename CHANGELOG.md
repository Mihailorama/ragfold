# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the [API stability policy](docs/api-stability.md) describes versioning and deprecations.

## [Unreleased]

## [0.2.0] - unreleased

### Added

- `ragfold.stores.PgVectorStore.search_hybrid` combines pgvector cosine search
  and PostgreSQL full-text search with weighted reciprocal rank fusion in one
  query. `ragfold.Retriever` uses it automatically in hybrid mode.
- `ragfold.stores.PgVectorStore` supports chunk upserts, deletion, hash lookup,
  cosine and full-text search on a caller-owned `ragfold.stores.AsyncConnection`.
  The caller controls migrations, transactions and row-level security.
- `ragfold.ingest_document` embeds new or changed chunks, removes stale chunks
  and returns a `ragfold.IngestReport` with counts and the embedding model.
  `ragfold.delete_document` removes a document's chunks and returns the count.
- `ragfold.Retriever` searches an existing store by vector, text or hybrid
  ranking, with optional async reranking and citation metadata.
  `ragfold.StoreEngine` adapts it for `EngineRouter` comparisons.
- `ragfold.MarkdownChunker` splits Markdown by heading and accepts a token
  counter. Install `ragfold[chunking]` to use it. The public `ragfold.Chunk`
  carries a stable ID, character offsets, heading path and normalized SHA-256
  hash. The dependency-free `RecursiveChunker` also supplies IDs and hashes.
- `ragfold.stores` exports `StoredChunk`, `ScoredChunk`, the async `VectorStore`,
  `TextSearchStore` and `HybridSearchStore` protocols, and `InMemoryVectorStore`.
  It supports chunk replacement, hash and model lookup, deletion, metadata
  filters, cosine search, BM25 and reciprocal rank fusion.
- `ragfold.stores` exports `PgVectorTable`, `create_statements` and `drop_statements`.
  Applications can generate pgvector table and index SQL for their own migrations
  without installing a database driver.
- `ragfold.Embedder` and `ragfold.CallableEmbedder` support caller-provided
  async embeddings for queries and documents with ordered batching, bounded
  concurrency and vector shape checks.
- Public export snapshots, strict type checks and Python 3.13 CI coverage.
- Cross-engine hybrid retrieval with Reciprocal Rank Fusion: pure
  `ragfold.fusion.reciprocal_rank_fusion(rankings, *, k=60, weights=None)`
  (deterministic, stdlib-only, with an explainable per-engine contribution and
  `consensus` breakdown) and `EngineRouter.retrieve_hybrid(..., engines=[...],
  weights=None)` which runs multiple engines concurrently over one prepared
  corpus and fuses them (`engine_name` like `rrf(bm25,text-rag)`). Public
  contract unchanged.
- Weighted fusion: optional per-engine `weights` (mapping or positional
  sequence) scale each engine's RRF contribution.
- Learnable weights: `ragfold.fusion_tuning.tune_rrf_weights(...)` grid-searches
  per-engine weights against a labelled query set to maximise a retrieval
  metric (deterministic, CI-light, uniform baseline always evaluated).
- CLI `ragfold hybrid <corpus> <query> --engines ... [--k --top-k --weights]`.
- MCP server (optional `mcp` extra, `ragfold-mcp` script) exposing
  `ragfold_list_engines`, `ragfold_retrieve`, `ragfold_hybrid_search`, and
  `ragfold_compare` so API, CLI, and MCP share one router and fusion. Works with
  the mcp 1.x `FastMCP` and 2.x `MCPServer` class names.
- Public `RagEngine` contract with `RetrievalResult` and `RagAnswer`.
- Offline lexical engines: `text-rag` TF-IDF and `bm25`.
- Gated dense adapters for sentence-transformers, OpenAI, Cohere Embed, and Voyage.
- Gated OCR-free visual adapters for ColPali, ColQwen2, PixelRAG, and DSE.
- Gated `wemm` adapter for WeMM-Embedding (Tencent/WeChat, Apache-2.0): unified multimodal dense retrieval with optional Matryoshka `truncate_dim`.
- Optional reranker interfaces for cross-encoder and Cohere Rerank.
- Framework stubs for LlamaIndex, Haystack, and txtai.
- Gated GitHub RAG fork adapters for LightRAG, RAG-Anything, and agentic-file-search.
- Optional LightRAG runtime path for configured `lightrag-hku` clients.
- Lifecycle stages for chunking, context compression, indexing, and promptfoo export.
- Engine router with auto-select, compare, and bounded batch processing.
- Evaluation metrics, dataset adapters, report generation, examples, and CLI.
- TDD proposals, docs, and light CI matrix.
- Release hygiene note: Do not push unless the user explicitly asks.
- PyPI publish workflow using trusted publishing, plus `docs/releasing.md`.

### Changed

- `ragfold.__version__` reads the installed distribution version.
- `ragfold[pgvector]` is now empty. It no longer installs `psycopg[binary]`
  or the `pgvector` Python package. Supply an asyncpg-compatible driver and
  install either former dependency separately if your application uses it.
- `ragfold[all]` now includes every non-development extra, including `wemm`
  and its Torch, Transformers and Pillow dependencies.
- Replaced placeholder README with docfold-grade package documentation.

### Deprecated

- `ragfold.vectorstores` still supports synchronous callers and the FAISS,
  Chroma, Qdrant and pgvector stubs. Importing it emits `DeprecationWarning`.
  Earliest removal is 0.4.0. Import `InMemoryVectorStore` from `ragfold.stores`,
  replace `VectorRecord` with `StoredChunk`, and migrate `add` and `query`
  to `await store.upsert(chunks)` and `await store.search_vector(vector, top_k=n)`.
- `pixelrag`, `dse`, `adaptive-chunking`, `agentic-file-search`, `evaluation`
  and `promptfoo` remain as empty extras for one release before removal.
  Drop them from install commands. Promptfoo export works without the PyPI
  wrapper, which is no longer installed.

### Fixed

- `mypy` clean across the whole package: annotated
  `_UnavailableVectorStore._raise` as `NoReturn` so the gated vector-store
  `add`/`query` methods type-check.
