---
purpose: "Async VectorStore protocol for stored chunks, with an in-memory reference store"
status: "DONE"
priority: "P0"
created: "2026-06-20"
plane: "RAGFOLD-19"
---

# Feature: Vector Stores

> Rescoped 2026-11-09 (starter-integration audit). The original scope was a sync
> `VectorStore` plus gated FAISS, Qdrant, Chroma and pgvector stubs. The stubs
> exist and raise `NotImplementedError`. Downstream apps (saas-agent-starter)
> need a real, async, Postgres-first store that runs inside the caller's
> transaction. This task now defines only the protocol and the in-memory
> reference store. pgvector lives in `PGVECTOR_SCHEMA.md`, `PGVECTOR_STORE.md`
> and `PGVECTOR_HYBRID_SEARCH.md`; Qdrant in `QDRANT_STORE.md`.

## Problem
The original synchronous `VectorStore` supported `add` and `query`. It lacked
deletion, filters, content hashes and embedding model IDs. Apps need these
to re-ingest documents idempotently and scope searches.

## Proposed Solution
Import the six public names from `ragfold.stores`. The deprecated
`ragfold.vectorstores` module retains the original synchronous API and gated
stubs for one minor release. Importing it warns of removal no earlier than 0.4.0.
The FAISS and Chroma stubs can be removed then.

- `StoredChunk` dataclass: `id`, `document_id`, `chunk_index`, `text`,
  `vector: list[float]`, `content_hash`, `embedding_model`,
  `metadata: dict[str, Any]`.
- `ScoredChunk`: `StoredChunk` fields without `vector`, plus `score` and
  `scores: dict[str, float]` (per-method breakdown, e.g. `vector`, `text`, `rrf`).
- All three protocols are `runtime_checkable` with async methods. Searches
  take a keyword-only `top_k` and default to `filter=None`. `VectorStore` defines
  - `upsert(chunks: Sequence[StoredChunk]) -> None`
  - `delete_documents(document_ids: Sequence[str]) -> int`
  - `delete_chunks(chunk_ids: Sequence[str]) -> int`
  - `chunk_hashes(document_id: str) -> dict[str, tuple[str, str]]`
    (chunk id -> `(content_hash, embedding_model)`; used by ingestion)
  - `search_vector(vector, *, top_k, filter: Mapping[str, Any] | None) -> list[ScoredChunk]`
- Optional protocol `TextSearchStore` with `search_text(query, *, top_k, filter)`
  and `HybridSearchStore` with `search_hybrid(query, vector, *, top_k, k=60, filter)`.
  `Retriever` (`RETRIEVER.md`) checks for these with `isinstance` on
  `runtime_checkable` protocols and falls back to `ragfold.fusion` when a store
  has vector and text search but no native hybrid.
- `filter` is equality on metadata keys only (`{"source": "upload"}`). No query
  language. Tenancy is the caller's job (RLS, or a filter key), never a store
  default.
- `InMemoryVectorStore` validates the full batch before replacing chunks by ID.
  Both delete methods return the number of chunks removed. Search filters
  before ranking. Hybrid search fuses up to `top_k` hits each from cosine
  and pure Python BM25 by chunk ID, then returns at most `top_k` hits with per-method
  scores and the fused `rrf` score.
- Dense, WeMM and ColPali benchmarks use the async store by default. They
  record the engine name as the model ID for their synchronous encoders.
  Dense and WeMM still accept injected synchronous stores. Async embedder
  integration and caching remain in `DENSE_ENGINES.md`.

## Affected Files
- `src/ragfold/stores/__init__.py`, `stores/base.py`, `stores/memory.py` - new.
- `src/ragfold/vectorstores.py`, `stores/_legacy.py` - synchronous compatibility.
- `src/ragfold/engines/{dense,wemm,visual}.py` and their tests in `tests/engines/`.
- `tests/stores/test_memory_store.py`, `tests/test_no_content_logging.py`.
- `docs/api-stability.md`, `tests/test_public_api.py`, `CHANGELOG.md` - public exports.

## Test Plan

### Unit / Functional Tests
The first failing test was `tests/stores/test_memory_store.py::test_upsert_replaces_chunk_with_same_id`.
- [x] Upsert of an existing id replaces text, vector, hash and model.
- [x] `delete_documents` and `delete_chunks` count only removed chunks.
- [x] `chunk_hashes` returns `(content_hash, embedding_model)` per chunk id.
- [x] `search_vector` orders by cosine similarity and respects `top_k` and `filter`.
- [x] `search_text` ranks a keyword match first; `search_hybrid` fuses with the
      same scores as `ragfold.fusion.reciprocal_rank_fusion` (k=60).
- [x] Dimension mismatch on upsert or search raises `ValueError` whose message
      contains the dimensions but no chunk text.
- [x] `InMemoryVectorStore` satisfies `isinstance(store, VectorStore)` and the
      two optional protocols.
- [x] Importing `ragfold.vectorstores` emits `DeprecationWarning`.
- [x] Success and failure paths keep content and vectors out of logs and errors.

### Integration / E2E Tests
- [x] Existing dense/wemm/visual engine tests stay green on the new store.

### Test Commands
```bash
pytest -m "not slow" tests/stores/test_memory_store.py tests/test_public_api.py \
  tests/test_no_content_logging.py tests/engines/test_{vectorstores,dense_engines,wemm_engine,registry_and_stubs}.py
```

## Edge Cases
- Empty store; `top_k <= 0`; empty `filter`.
- Chunks of mixed embedding models in one store: search does not filter by
  model; ingestion re-embeds (see `INGESTION_PIPELINE.md`).
- Zero vector (cosine undefined) scores 0.0.

## Out of Scope
- pgvector, Qdrant (own proposals).
- FAISS and Chroma adapters.
- Sparse vectors, multi-vector (late-interaction) storage.
