---
purpose: "Export pgvector table/index DDL as data the app applies through its own migrations"
status: "DONE"
priority: "P0"
created: "2026-11-09"
plane: "RAGFOLD-10"
---

# Feature: pgvector Schema Export

## Problem
A pgvector store needs a table with a vector column, a full-text column and three
search and lookup indexes. Apps with their own migration tool (saas-agent-starter
uses Drizzle migrations, RLS policies and expand/contract rules) cannot let a library run
`CREATE TABLE` at runtime. They also add their own columns (`org_id`) and
policies. Ragfold supplies SQL for the application to apply.

## Proposed Solution
`ragfold.stores` exports three names from `pgvector_schema.py`. The module uses
only the standard library and performs no I/O.

- `PgVectorTable` is a frozen dataclass shared by the DDL and the planned store
  (`PGVECTOR_STORE.md`). Its fields are
  `name` (schema-qualified allowed), `dimension`, column names (`id`,
  `document_id`, `chunk_index`, `text`, `embedding`, `tsv`, `content_hash`,
  `embedding_model`, `metadata`) with defaults, `text_search_config="simple"`,
  `distance="cosine"` (the only supported distance, `vector_cosine_ops`, operator `<=>`).
  Table, column and text search configuration names must match
  `[A-Za-z_][A-Za-z0-9_]*`. Only the table may have a schema prefix.
  Use unquoted PostgreSQL names and avoid reserved words.
- `create_statements(table, *, extra_columns: Sequence[str] = (), create_extension: bool = False) -> list[str]`:
  `CREATE TABLE IF NOT EXISTS` with a text primary key, JSONB metadata and
  `tsv tsvector GENERATED ALWAYS AS (to_tsvector('<config>'::regconfig, text)) STORED`,
  an HNSW index (`USING hnsw (embedding vector_cosine_ops)`), a GIN index on
  `tsv`, a btree on `document_id`, and `UNIQUE (document_id, chunk_index)`.
  `extra_columns` are trusted raw SQL definitions from the application (e.g.
  `"org_id text NOT NULL"`). The application owns all RLS policies.
- `drop_statements(table) -> list[str]` returns only `DROP TABLE IF EXISTS` for
  test cleanup. It leaves the vector extension installed.
- An app that defines the table in its own ORM only needs `PgVectorTable` with
  its column names.

## Affected Files
- `src/ragfold/stores/{__init__,pgvector_schema}.py` - exports and SQL generation.
- `tests/stores/test_pgvector_schema.py` - golden SQL and validation.
- `tests/test_{public_api,no_content_logging}.py` - snapshot and sentinel checks.
- `docs/api-stability.md` and `CHANGELOG.md` - public API.
- `.github/workflows/ci.yml` - strict type checks for `ragfold.stores`.

## Test Plan

### Unit / Functional Tests
- [x] Default table renders the exact expected SQL (golden string).
- [x] A schema-qualified table supports custom columns, English search and cleanup.
- [x] `extra_columns` are inserted verbatim before the unique constraint.
- [x] Invalid identifiers, text search configurations and distances raise `ValueError`.
- [x] Dimensions must be integers from 1 through 2000.
- [x] `create_extension=True` adds `CREATE EXTENSION IF NOT EXISTS vector` first.
- [x] Logs and validation errors omit sentinel content.

### Integration / E2E Tests
This step tests SQL as data. The store integration tests in `PGVECTOR_STORE.md`
can verify creation, reapplication and cleanup against Postgres.

### Test Commands
```bash
pytest -m "not slow" tests/stores/test_pgvector_schema.py tests/test_{public_api,no_content_logging}.py
```

## Edge Cases
- `halfvec` for dimensions above the 2,000-dimension HNSW limit of `vector`
  (pgvector README, "HNSW"): out of scope here, raise `ValueError` above 2000
  with a pointer to the follow-up.
- Multilingual corpora: `simple` config is the default because it does no
  stemming; per-document language is a follow-up.

## Out of Scope
- Running migrations, creating roles or RLS policies.
- IVFFlat, DiskANN (pgvectorscale), `pg_textsearch` BM25.
