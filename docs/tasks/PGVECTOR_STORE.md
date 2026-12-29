---
purpose: "Real pgvector VectorStore over a caller-owned async connection, RLS-friendly"
status: "DONE"
priority: "P0"
created: "2026-11-09"
plane: "RAGFOLD-11"
---

# Feature: pgvector Store

## Problem
The deprecated synchronous `PGVectorStore` stub remains for compatibility. A
multi-tenant app such as saas-agent-starter runs every tenant query in its own
transaction after `set_config('app.org_id', ...)`, under Postgres RLS. A store
that opens its own connection or transaction would bypass that scoping.

## Proposed Solution
`ragfold.stores` exports two names from `pgvector.py` with no runtime dependencies.

- `AsyncConnection` Protocol with the asyncpg method shapes ragfold uses:
  `execute(query, *args)`, `fetch(query, *args)`, `executemany(query, args)`.
- `PgVectorStore(conn, table, *, iterative_scan="off", ef_search=None, filter_columns=())`
  implements `VectorStore` and `TextSearchStore` from `VECTOR_STORES.md`:
  - `upsert`: one `executemany` of `INSERT ... ON CONFLICT (id) DO UPDATE`.
    The app supplies defaults for any required extra columns such as `org_id`.
  - `delete_documents` / `delete_chunks`: `DELETE ... WHERE ... = ANY($1)`,
    returns the row count parsed from the command tag.
  - `chunk_hashes`: `SELECT id, content_hash, embedding_model ... WHERE document_id = $1`.
  - `search_vector`: `ORDER BY embedding <=> $1::text::vector LIMIT $2`, score
    `1 - distance`. Vectors are sent as pgvector text literals (`'[0.1,0.2]'`),
    so the caller does not have to register a codec.
  - `search_text` uses the table's search configuration with `websearch_to_tsquery`
    and ranks matches by `ts_rank_cd`. Both searches return `ScoredChunk` with
    per-method scores. The retriever's concurrent fallback searches run serially
    on the shared connection.
  - When `iterative_scan` or `ef_search` is set, the store issues
    `SET LOCAL hnsw.iterative_scan = ...` / `SET LOCAL hnsw.ef_search = ...`
    before vector search. [SET LOCAL](https://www.postgresql.org/docs/current/sql-set.html)
    requires literals. Only `relaxed_order`, `strict_order` and positive integer
    search sizes are emitted. Settings last until the caller's transaction ends
    and have no effect outside one. Iterative scans require pgvector 0.8.0+.
- Contract, enforced by tests: the store never calls `BEGIN`, `COMMIT`,
  `ROLLBACK`, `set_config`, any DDL, or opens a connection. All data uses bind
  parameters, including metadata keys, search configuration and limits.
- `filter` keys must be names in an allow-list given to the constructor
  (`filter_columns=("org_id", "metadata.source")`). Names follow `PgVectorTable`
  identifier rules. All predicates must match. String metadata filters use
  `metadata->>'key'`, other values use JSONB equality so an absent key cannot
  match JSON null. Unknown keys raise `ValueError` before any SQL runs.
- The `pgvector` extra is empty. Only the `test` extra declares `asyncpg`.

## Affected Files
- `src/ragfold/stores/{__init__,pgvector}.py` - public exports and implementation.
- `pyproject.toml`, `README.md`, `CHANGELOG.md` - extras, pytest marker and usage.
- `tests/stores/test_pgvector_store.py` - fake-connection unit tests.
- `tests/stores/test_pgvector_store_pg.py` - real Postgres (`slow`, `postgres`).
- `tests/test_{public_api,no_content_logging,optional_extras}.py` - contract checks.

## Test Plan

### Unit / Functional Tests
First RED run: `tests/stores/test_pgvector_store.py::test_store_never_manages_transactions_or_ddl`.
- [x] Recording connection enforces transaction ownership and parameter binding.
- [x] `upsert` sends one `executemany` with bind parameters in column order.
- [x] `search_vector` SQL uses `<=>` and `LIMIT $n` with a text vector parameter.
- [x] `iterative_scan="relaxed_order"` emits `SET LOCAL hnsw.iterative_scan = relaxed_order` first.
- [x] Both searches respect allow-listed columns, metadata and custom names.
- [x] Hash lookup and both delete counts use the configured columns.
- [x] Public exports, optional dependencies and content-free diagnostics.

### Integration / E2E Tests
Written, pending live verification. Set `RAGFOLD_TEST_PG_DSN` to a disposable
pgvector database with permission to create the extension, tables and a test
role. Each test rolls back.
- [ ] Round trip with replacement, mixed models, both searches and deletes.
- [ ] RLS proof with a non-owner role and two organizations scoped by
      `current_setting('app.org_id', true)`. The smaller tenant gets fewer
      than `top_k` hits with iterative scans off and a full page with them on.

### Test Commands
```bash
pytest -m "not slow" tests/stores/test_pgvector_store{,_pg}.py tests/test_{public_api,no_content_logging,optional_extras}.py
pytest -m postgres tests/stores/test_pgvector_store_pg.py
```

## Edge Cases
- Empty writes and nonpositive search limits issue no SQL.
- Upsert with a vector of the wrong dimension: Postgres raises. Driver errors
  propagate unchanged.
- `top_k` larger than the row count.
- Search spans embedding models. Ingestion handles re-embedding.

## Out of Scope
- Native hybrid fusion in SQL (`PGVECTOR_HYBRID_SEARCH.md`).
- Connection pools, retries, psycopg/SQLAlchemy adapters.
- A default CI job with a Postgres service (open question in `ROADMAP.md`).
