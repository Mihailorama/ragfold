---
purpose: "Idempotent ingestion primitives: chunk, hash, embed only what changed, upsert, delete"
status: "DONE"
priority: "P0"
created: "2026-11-09"
plane: "RAGFOLD-7"
---

# Feature: Ingestion Pipeline

## Problem
Every app re-implements the same loop: chunk a document, embed, write, and on
re-upload work out what changed. Done naively it re-embeds everything (cost),
leaves stale chunks behind, or mixes embedding models after a model change.

## Proposed Solution
The dependency-free `src/ragfold/ingest.py` uses the existing `Chunker`,
`Embedder` and `VectorStore` protocols. Import the public API from `ragfold`.

```python
from ragfold import IngestReport, delete_document, ingest_document

report: IngestReport = await ingest_document(
    document_id, text, chunker=chunker, embedder=embedder, store=store,
    metadata=metadata, force=False,
)
removed = await delete_document(document_id, store=store)
```

- Pass parsed text from docfold or another source. Each chunk must have a
  unique ID within the document and a content hash.
- After chunking, compare each ID, hash and `embedder.model` against
  `store.chunk_hashes(document_id)`. Embed only new or changed chunks with
  `input_type="document"`. Call `store.upsert` before `store.delete_chunks`
  removes obsolete IDs.
- `IngestReport` contains `chunks_total`, `embedded`, `unchanged`, `deleted`
  and `embedding_model`.
- The caller controls the transaction and RLS scope. Ragfold never commits.
- Each upsert copies offsets, heading path and chunk metadata. Caller
  `metadata` wins on key conflicts. Unchanged chunks keep their stored metadata.
  Use `force=True` to re-embed every chunk when only metadata or offsets change.

## Affected Files
- `src/ragfold/ingest.py` - new.
- `src/ragfold/__init__.py` - exports.
- `tests/test_ingest.py`, `tests/test_no_content_logging.py` - in-memory store,
  counting fake embedder and content checks.
- `tests/test_public_api.py`, `CHANGELOG.md` - public exports.

## Test Plan

### Unit / Functional Tests
The first failing test was `tests/test_ingest.py::test_reingesting_unchanged_document_embeds_nothing`.
- [x] First ingest embeds every chunk and report counts match.
- [x] Re-ingesting identical text skips embedding and writes.
- [x] Edits and additions embed only changed or new chunks.
- [x] Shorter and empty versions remove obsolete chunks only from that document.
- [x] Changing `embedder.model` and passing `force=True` each re-embed all chunks.
- [x] `delete_document` removes all chunks and returns the count.
- [x] Invalid chunk IDs, missing hashes and malformed vector batches fail before writes.
- [x] Embedder failure leaves the store unchanged.
- [x] Stored metadata includes chunk locations and caller metadata.
- [x] Logs, reports and Ragfold errors contain no document text. Caller exceptions propagate unchanged.

### Integration / E2E Tests
- [ ] Pending `PGVECTOR_STORE.md`. Run the same scenarios against `PgVectorStore`
      inside a caller transaction with rollback on embedder failure.

### Test Commands
```bash
pytest -m "not slow" tests/test_ingest.py tests/test_public_api.py tests/test_no_content_logging.py
```

## Edge Cases
- Empty text: deletes all existing chunks of the document.
- Two documents with identical chunks: ids differ by `document_id`, both stored.
- Concurrent ingest of the same document: the caller serialises (documented;
  the starter uses one Temporal workflow per document).

## Out of Scope
- Queues, retries, scheduling, file watching (CocoIndex adapter stays separate).
- Parsing.
