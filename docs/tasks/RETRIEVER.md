---
purpose: "Production Retriever: embed query, store search (vector/text/hybrid), optional rerank"
status: "DONE"
priority: "P0"
created: "2026-11-09"
plane: "RAGFOLD-18"
---

# Feature: Retriever

## Problem
`EngineRouter` and the engines re-index a corpus passed in on every call; that
is right for benchmarks but not for an app with a persistent index. There is no
entry point that takes a query and returns passages from a store.

## Proposed Solution
Import both classes from `ragfold`:

```python
from ragfold import Retriever, StoreEngine

retriever = Retriever(embedder=..., store=..., reranker=None,
                      mode="hybrid", candidates=40)
result = await retriever.search(query, top_k=8, filter=None)  # RetrievalResult
```

- `mode="vector"|"text"|"hybrid"`. Hybrid uses `store.search_hybrid` when the
  store implements `HybridSearchStore`; otherwise it runs vector and text search
  concurrently and fuses by chunk ID with `ragfold.fusion.reciprocal_rank_fusion`.
  The fallback and text mode require `TextSearchStore`. If either fallback
  search fails, the other is cancelled and awaited before returning control.
- Vector and hybrid modes embed the query once with `input_type="query"`.
  Text mode needs no embedder.
- With an async reranker, fetch up to `candidates` hits and await
  `rerank(query, passages, top_n=top_k)` as specified in `RERANKERS.md`.
  Without one, request `top_k` directly.
- Returns the public `RetrievalResult` (`engine_name="retriever(<mode>)"`);
  each `RetrievedPassage` carries `chunk_id`, `document_id`, `start`, `end`,
  `heading_path`, `scores` and `embedding_model` in `metadata`, which citations
  use (`CITATIONS.md`). As in the dense engines, `passage.document_id` is the
  chunk ID. The parent ID is `passage.metadata["document_id"]`.
  `processing_time_ms` is set and `token_cost` stays 0.
- Register `StoreEngine(retriever)` with `EngineRouter` to compare a persistent
  index with other engines. The adapter ignores the supplied corpus and sets
  `result.metadata["corpus_ignored"] = True`.

## Affected Files
- `src/ragfold/retriever.py` - new.
- `src/ragfold/__init__.py` - exports.
- `tests/test_retriever.py`, `tests/test_no_content_logging.py` - behavior and privacy.
- `tests/test_public_api.py`, `CHANGELOG.md` - public exports.

## Test Plan

### Unit / Functional Tests
The first failing test was `tests/test_retriever.py::test_hybrid_retriever_returns_keyword_and_semantic_hits`.
- [x] Hybrid over `InMemoryVectorStore` returns both a keyword-only and a semantic-only match.
- [x] Native hybrid runs once. The fallback runs both searches concurrently and fuses by chunk.
- [x] Vector and hybrid searches embed once with `input_type="query"`. Text skips embedding.
- [x] Reranker sees `candidates` passages and the result has at most `top_k`.
- [x] Passage metadata carries `chunk_id`, offsets and `scores`.
- [x] `filter` is forwarded to the store.
- [x] `StoreEngine` works in `EngineRouter.compare`.
- [x] Success and failure paths keep content out of logs and Ragfold errors.

### Integration / E2E Tests
- [ ] `postgres`: `Retriever` over `PgVectorStore` inside an RLS-scoped transaction.
      Pending the store and native hybrid implementation in `PGVECTOR_HYBRID_SEARCH.md`.

### Test Commands
```bash
pytest -m "not slow" tests/test_retriever.py tests/test_public_api.py tests/test_no_content_logging.py
```

## Edge Cases
- Blank queries and nonpositive `top_k` return empty results without calling any stage.
- Store returns fewer than `top_k`.
- Embedder dimension differs from stored vectors: store raises; propagate.

## Out of Scope
- Answer generation (the app calls its own model; `CITATIONS.md` prepares context).
- Query rewriting / multi-query expansion (needs model calls; a caller hook later).
