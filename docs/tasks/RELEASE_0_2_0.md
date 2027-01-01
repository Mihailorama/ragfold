---
purpose: "Prepare ragfold 0.2.0 and verify the offline hybrid search example"
status: "OPEN"
priority: "P1"
created: "2027-01-01"
plane: "RAGFOLD-25"
---

# Prepare ragfold 0.2.0

## Problem
The README uses `retrieve_hybrid`, which is missing from PyPI version 0.1.0.
[Release preparation](https://tasks.aiagentlbs.com/sg/browse/RAGFOLD-25/) brings the package and example into sync.

## Proposed Solution
Show BM25 and vector search with weighted RRF using a toy embedder.
Explain what callers supply for pgvector. Set the release date on release day.

## Affected Files
- `pyproject.toml`, `CHANGELOG.md` and `docs/releasing.md` cover the release.
- `README.md` and `tests/test_project_docs.py` cover the example and its output.

## Test Plan

### Unit / Functional Tests
Check the README sections, public API and package extras.

### Integration / E2E Tests
Run the first Python block without site packages and compare stdout with the next block.

### Test Commands
```bash
nice -n 10 env PYTHONPATH=src python -m pytest tests/test_project_docs.py tests/test_public_api.py tests/test_optional_extras.py -m "not slow"
```

## Edge Cases
The example must work without credentials, model downloads or optional packages.

## Out of Scope
Tags, publishing, pushes and live database tests.
