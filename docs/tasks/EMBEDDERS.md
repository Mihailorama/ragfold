---
purpose: "Async injectable Embedder protocol so model calls stay in the caller"
status: "DONE"
priority: "P0"
created: "2026-11-09"
plane: "RAGFOLD-5"
---

# Feature: Embedder Protocol

## Problem
The benchmark engines use synchronous embedders. Downstream apps such as
saas-agent-starter need to send queries and documents through their own async
gateway and expose the model ID and vector dimension to the retrieval pipeline.

## Proposed Solution
New module `src/ragfold/embeddings.py`, stdlib only:

- `Embedder` `runtime_checkable` Protocol:
  - `model: str` (for the ingestion pipeline to record on stored chunks), `dimension: int`.
  - `async embed(texts: Sequence[str], *, input_type: Literal["query", "document"]) -> list[list[float]]`.
- `CallableEmbedder(fn, *, model: str, dimension: int, batch_size: int = 64, max_concurrency: int = 1)`:
  awaits `fn(batch, input_type)` with two positional arguments. Concurrent
  calls on the same instance share the limit of `max_concurrency` batches.
  Each batch must return one vector of length `dimension` per input.
  Results follow input order even if batches finish out of order.
- The caller supplies the model ID and dimension and handles all model calls,
  retries, caching and rate limiting.

## Affected Files
- `src/ragfold/embeddings.py` - new.
- `src/ragfold/__init__.py` - export `Embedder`, `CallableEmbedder`.
- `tests/test_embeddings.py` - new.
- `tests/test_no_content_logging.py` - check success, validation and caller errors.
- `tests/test_public_api.py` and `CHANGELOG.md` - record the public exports.

## Test Plan

### Unit / Functional Tests
- [x] 130 texts with `batch_size=64` produce three calls and preserve input order.
- [x] The callable receives `input_type` and any empty strings.
- [x] Wrong counts or dimensions raise `ValueError` with only the expected and actual sizes.
- [x] Concurrent requests with `max_concurrency=2` have at most two batches in flight.
- [x] Empty input returns `[]` without calling `fn`.
- [x] `CallableEmbedder` satisfies `isinstance(x, Embedder)`.
- [x] Nonpositive dimension, batch size or concurrency raises `ValueError`.
- [x] Caller exceptions propagate unchanged. The adapter logs no content.

### Integration / E2E Tests
None. Provider adapters are covered by `EMBEDDER_ADAPTERS.md`.

### Test Commands
```bash
pytest -m "not slow" tests/test_embeddings.py tests/test_public_api.py tests/test_no_content_logging.py
```

## Edge Cases
- Empty strings are passed through; the callable decides.
- The callable raises: exception propagates unchanged.
- Matryoshka truncation is the callable's job (or `wemm`'s `truncate_dim`).

## Out of Scope
- Migrating the benchmark engines (`DENSE_ENGINES.md`).
- Concrete providers (`EMBEDDER_ADAPTERS.md`).
- Sparse and multi-vector embeddings.
