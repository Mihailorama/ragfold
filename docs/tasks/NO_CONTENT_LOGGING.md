---
purpose: "Guarantee ragfold never puts document, chunk or query text in logs or exception messages"
status: "DONE"
priority: "P0"
created: "2026-11-09"
plane: "RAGFOLD-8"
---

# Feature: No Content in Logs

## Problem
Downstream apps hold user documents under privacy rules (saas-agent-starter:
"never log prompt or completion content or personal data; log ids and
counts"). As ragfold gains ingestion and stores, one careless
`logger.debug(chunk.text)` or `ValueError(f"bad chunk {text}")` would leak
content into the app's logs and error tracker.

## Proposed Solution
- Golden rule in `docs/conventions/golden-rules.md`: "No content in logs:
  ragfold logs and raises with ids, counts, dimensions and hashes only, never
  document, chunk, query or answer text, vectors, or metadata values."
- `ragfold` uses `logging.getLogger("ragfold.<module>")` only (no `print`
  outside `cli.py`), with no handlers configured.
- The shared `sentinel` fixture puts `SENTINEL-<uuid>` in documents, queries,
  answers and metadata. The harness captures logs at `DEBUG` and checks each
  record, including structured fields, and the `str()` of ragfold errors.
- Extend the harness as ingest, stores, filters, retrievers, rerankers and
  citations land. Include failures such as an unknown filter key.

## Affected Files
- `docs/conventions/golden-rules.md`, `AGENTS.md`, `CLAUDE.md` - rule (CLAUDE.md
  imports AGENTS.md; summary line only).
- `tests/test_no_content_logging.py` - new.
- `tests/conftest.py` - `sentinel` fixture.
- `src/ragfold/engines/github_rag.py` - keep invalid client values out of conversion errors.
- `src/ragfold/engines/router.py` - record only exception types in `BatchResult.errors`.

## Test Plan

### Unit / Functional Tests
- [x] Router `retrieve`, `retrieve_hybrid` and `compare` preserve sentinel content
  through chunking and fusion without logging it.
- [x] Wrong score and fusion weight counts and vector dimension mismatches
  on add and query raise errors without content.
- [x] Malformed client results and batch failures do not echo user content.
- [x] No `print()` calls in `src/ragfold` outside `cli.py`.

### Integration / E2E Tests
None.

### Test Commands
```bash
pytest tests/test_no_content_logging.py -m "not slow"
```

## Edge Cases
- Exceptions from injected callables (embedder, reranker, LLM client) are the
  caller's; ragfold does not wrap them with text.
- CLI output is user-facing by design and exempt.

## Out of Scope
- Redacting content inside third-party libraries' logs.
