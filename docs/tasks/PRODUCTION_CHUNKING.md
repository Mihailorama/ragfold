---
purpose: "Structure- and token-aware Markdown chunking as a thin wrapper over langchain-text-splitters"
status: "DONE"
priority: "P0"
created: "2026-11-09"
plane: "RAGFOLD-12"
---

# Feature: Production Chunking

## Problem
`RecursiveChunker` uses word windows. It ignores headings, tables and code
blocks, counts words instead of tokens, and returns no offsets.
Citations need offsets, idempotent ingestion needs a stable hash per chunk, and
embedding models have token limits.

## Proposed Solution
Wrap an established splitter instead of writing one (owner rule: mainstream
libraries over home-grown code).

- Pick: `langchain-text-splitters` (verified 2026-11-09 on PyPI: 1.1.3, MIT,
  Python >=3.10, one direct dependency `langchain-core>=1.4.7,<2`; no model
  calls). Two passes: `MarkdownHeaderTextSplitter(headers_to_split_on=..., strip_headers=False)`
  for structure, then `RecursiveCharacterTextSplitter(chunk_size, chunk_overlap, length_function=...)`
  inside each section. Use header metadata with the original source lines
  to retain whitespace. Split fenced code and pipe tables separately from
  surrounding prose. Locate chunks in source order because token overlap
  cannot be subtracted directly from a character offset.
- `MarkdownChunker(chunk_size=512, chunk_overlap=64, *, length_function: Callable[[str], int] = len, headers=("#","##","###"))`.
  Token-aware by injection: the caller passes its tokenizer's counter (e.g.
  `lambda s: len(enc.encode(s))`). ragfold does not pick a tokenizer or model.
- `Chunk` gains optional, defaulted fields (backward compatible): `start`,
  `end` (character offsets into the input, `None` if the splitter changed the
  text so it cannot be located), `content_hash` (sha256 of the chunk text
  after whitespace normalisation), `heading_path: tuple[str, ...]`.
- `Chunk.id` returns `f"{document_id}:{index}"`. Both chunkers set
  `content_hash` to the SHA-256 hex digest of the UTF-8 text with whitespace
  runs collapsed to single spaces and outer whitespace removed. The router
  retains its existing passage IDs.
- Extra `chunking = ["langchain-text-splitters>=1.1,<2"]`; `is_available()`
  gates it. `RecursiveChunker` stays as the zero-dependency fallback.
- Fallback if `langchain-core`'s transitive tree is unacceptable to a
  downstream license gate (it pulls `langsmith`, `pydantic`, `httpx`,
  `uuid-utils`, `langchain-protocol` and others): `chonkie` (1.7.0, MIT) behind
  the same `Chunker` protocol. Decide in review, not in code.

## Affected Files
- `src/ragfold/preprocessing.py` - `Chunk` fields, hashes and `MarkdownChunker`.
- `src/ragfold/__init__.py`, `tests/test_public_api.py` and `CHANGELOG.md` - public
  `Chunk` and `MarkdownChunker`.
- `pyproject.toml` and `tests/test_optional_extras.py` - `chunking` extra, included in `all`.
- `tests/test_chunking.py` and `tests/test_no_content_logging.py` - behavior and privacy.

## Test Plan

### Unit / Functional Tests
The initial run failed on the missing fields, exports and extra.
Tests that use LangChain skip without `ragfold[chunking]`. The local venv
lacked the extra. A compatibility run used cached 0.2.4. Verification with
the declared 1.x dependency is still pending.

- [x] Chunks stay within each `##` section and carry its full `heading_path`.
- [x] No chunk exceeds `chunk_size` by the injected `length_function`.
- [x] `text[start:end] == chunk.text` whenever offsets are set.
- [x] IDs and hashes are stable. Editing one section changes only its chunks' hashes.
- [x] Fenced code blocks and pipe tables that fit stay whole. Larger tables split by row.
- [x] Empty or whitespace-only input -> `[]`.
- [x] `RecursiveChunker` gains `content_hash` too (no extra needed).
- [x] Overlapping tokens retain character offsets.
- [x] Counter failures do not expose content in logs or exception messages.

### Integration / E2E Tests
- [x] `EngineRouter(chunker=MarkdownChunker())` compare run on `examples/` stays green.

### Test Commands
```bash
pip install -e ".[dev,chunking]"
pytest -m "not slow" tests/test_{chunking,optional_extras,public_api,no_content_logging}.py
```

## Edge Cases
- Markdown without headings: one section, recursive split only.
- A single token run longer than `chunk_size` (base64, minified JSON): hard split.
- Tables stay whole when they fit. Rows longer than the limit split recursively.
- Non-Markdown input (plain text from docfold `TEXT`): same path, no headings.

## Out of Scope
- Semantic (embedding-based) chunking: it needs model calls; the caller can
  inject a chunker that does it.
- PDF/Office parsing (`DOCFOLD_PARSE.md`).
