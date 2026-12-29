---
purpose: "Postgres full-text plus pgvector hybrid search with Reciprocal Rank Fusion in one SQL query"
status: "DONE"
priority: "P0"
created: "2026-11-09"
plane: "RAGFOLD-9"
---

# Feature: pgvector Hybrid Search

## Problem
Vector search alone misses exact terms (product codes, names, error strings);
keyword search alone misses paraphrases. The pgvector README ("Hybrid Search")
recommends combining it with Postgres full-text search and merging with
Reciprocal Rank Fusion, which ragfold already implements in Python
(`ragfold.fusion`). Doing the fusion in SQL keeps it to one round trip inside
the caller's transaction and RLS scope.

## Proposed Solution
`PgVectorStore` already implements `TextSearchStore` (`PGVECTOR_STORE.md`).
Adding `search_hybrid` satisfies `HybridSearchStore` from `VECTOR_STORES.md`,
so `Retriever` automatically uses one query for hybrid searches.

- `search_text` and the hybrid text branch bind the table's `text_search_config`
  and query to `websearch_to_tsquery`, then order matches by `ts_rank_cd`.
- `search_hybrid(query, vector, *, top_k, k=60, candidates=40, weights=(1.0, 1.0), filter=None)`:
  one statement with two CTEs, each ranked with `ROW_NUMBER()` and limited to
  `candidates`, then `FULL OUTER JOIN` on `id` and
  `score = w_v / (k + vector_rank) + w_t / (k + text_rank)` (missing rank adds 0).
  Same formula, `k` default and weights semantics as
  `ragfold.fusion.reciprocal_rank_fusion`, so Python and SQL fusion agree.
  Supply weights in vector, text order or by name (`vector`, `text`). Missing
  weights default to 1. Each `ScoredChunk.scores` carries `rrf` and one-based
  `vector_rank` and `text_rank` values. Zero indicates an absent rank.
- Both CTEs use the same allow-listed filters before ranking. Optional HNSW
  `SET LOCAL` settings run once before the query, as in `PGVECTOR_STORE.md`.

## Affected Files
- `src/ragfold/stores/pgvector.py` - native hybrid search and shared query helpers.
- `tests/stores/test_pgvector_store.py`, `tests/stores/test_pgvector_store_pg.py`.
- `tests/test_public_api.py`, `tests/test_no_content_logging.py`, `CHANGELOG.md`.

## Test Plan

### Unit / Functional Tests
The RED run included `tests/stores/test_pgvector_store.py::test_hybrid_sql_uses_rrf_with_k_and_weights_as_parameters`.
- [x] Hybrid SQL contains both CTEs, `websearch_to_tsquery`, `<=>`, and binds
      `k`, weights and `candidates` as parameters.
- [x] The SQL score expression agrees with Python fusion for shared and one-sided hits.
- [x] Text search uses the table's `text_search_config`.
- [x] Filters appear in both CTEs.
- [x] Native dispatch, rank breakdown, settings, public API and content-free diagnostics.

### Integration / E2E Tests
Written, pending live verification with the disposable database described in
`PGVECTOR_STORE.md`.

- [ ] `postgres`: a fixture corpus where a keyword-only document and a
      semantic-only document both appear in hybrid top-k but not in the other
      single-method top-k.
- [ ] `postgres`: SQL fused order equals `reciprocal_rank_fusion` over the two
      single-method results for the same fixture (parity test).
- [ ] `postgres`: RLS-scoped hybrid search returns only the current org's rows.

### Test Commands
```bash
pytest -m "not slow" tests/stores/test_pgvector_store{,_pg}.py tests/test_{public_api,no_content_logging}.py
RAGFOLD_TEST_PG_DSN=postgresql://... pytest -m postgres tests/stores/test_pgvector_store_pg.py
```

## Edge Cases
- Nonpositive limits return no hits. Negative `k` raises before any SQL runs.
- If the configured dictionary removes every term, only the vector ranking contributes.
- Ties in fused score: order by `(score desc, consensus desc, min rank, id)`, the
  same tie-break as `ragfold.fusion`.
- The default `simple` configuration does no stemming. Choose a language-specific
  configuration for the table when needed. Per-document configuration is deferred.

## Out of Scope
- True BM25 in Postgres (`pg_textsearch`, ParadeDB) - only behind an eval that
  shows a gain; ParadeDB `pg_search` is AGPL-3.0.
- Reranking (the `Retriever` applies it after this stage).
