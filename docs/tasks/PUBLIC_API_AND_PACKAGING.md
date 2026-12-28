---
purpose: "Stable typed public API, semver/deprecation policy and clean permissive extras for downstream use"
status: "DONE"
priority: "P0"
created: "2026-11-09"
plane: "RAGFOLD-13"
---

# Feature: Public API and Packaging

## Problem
Downstream projects need stable imports, typed signatures and permissive
extras. Before M0, the version was duplicated, public exports had no
regression check or deprecation policy, and the `pgvector` extra installed
the LGPL driver `psycopg[binary]`. The Promptfoo exporter never used the
PyPI wrapper installed by its extra.

## Proposed Solution
- [API stability](../api-stability.md) covers `__all__` in `ragfold`,
  `ragfold.engines`, `ragfold.rerankers` and `ragfold.evaluation`. Extend the
  policy, snapshot and strict checks as `stores`, `embeddings`, `ingest`,
  `retriever` and `citations` land in later milestones.
- `tests/test_public_api.py`: snapshot of every public name per module; a diff
  fails until the snapshot and `CHANGELOG.md` are updated together.
- `mypy --strict` on the public modules (CI job step), not on engine adapters.
- `__version__` comes from `importlib.metadata.version("ragfold")`, with
  `0+unknown` for uninstalled source trees.
- Drop `psycopg` without adding a driver. Keep the `pgvector` package for the
  current adapter's availability check until `PGVECTOR_STORE.md` replaces it.
  Keep the empty placeholders and `promptfoo` for one release (see changelog).
  Check normalized direct requirements against a small copyleft deny-list.
- Classifiers: add Python 3.13, set `Development Status :: 4 - Beta` at 0.5,
  `5 - Production/Stable` at 1.0.

## Affected Files
- `src/ragfold/{__init__,rerankers,fusion_tuning}.py` - version, exports and metric types.
- `pyproject.toml` - extras and classifiers.
- `docs/api-stability.md`, `README.md` and `CHANGELOG.md`.
- `tests/test_public_api.py`, `tests/test_optional_extras.py` and `tests/test_project_docs.py`.
- `.github/workflows/ci.yml` - `mypy --strict` step, Python 3.13 in the matrix.

## Test Plan

### Unit / Functional Tests
- [x] `test_no_copyleft_packages_in_extras` failed first on `psycopg` and now passes.
- [x] The snapshot rejects added and removed names in every public module.
- [x] `ragfold.__version__` equals the installed distribution version.
- [x] `test_ci_matrix_is_light_and_cross_platform` covers 3.13.
- [x] Deprecated extras are empty and `all` includes every non-development extra.

### Integration / E2E Tests
Configured in the CI package job, pending a CI run.

- [ ] `python -m build && twine check dist/*` in CI (no upload).
- [ ] A downstream type-check smoke: a file using the public API passes
      `mypy --strict` with the installed wheel (proves `py.typed` works).

### Test Commands
```bash
pytest -m "not slow" tests/test_{optional_extras,public_api,project_docs,no_content_logging}.py
mypy --strict --follow-imports=silent src/ragfold/{__init__,fusion,fusion_tuning,rerankers}.py \
  src/ragfold/engines/{__init__,base,router}.py src/ragfold/evaluation
```

## Edge Cases
- Removing an extra breaks `pip install ragfold[promptfoo]` for existing users:
  keep it as an empty extra for one release, then remove.
- `all` extra must be kept in sync (test asserts it lists every non-dev extra).

## Out of Scope
- Generated API reference site (`DOCS.md`).
- Changing the `RagEngine` contract.
