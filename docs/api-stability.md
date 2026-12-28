# API stability

The public Python API consists of the names in `__all__` in `ragfold`,
`ragfold.engines`, `ragfold.evaluation`, `ragfold.rerankers` and `ragfold.stores`.
Import each name from the module that exports it. Modules beginning with an
underscore are private. Other importable names may change without warning.

`ragfold.__version__` reports the installed distribution version. A source
checkout without distribution metadata reports `0+unknown`.

## Deprecations

During **0.x**, breaking changes can ship only in a minor release. The
previous minor must emit a `DeprecationWarning` when the deprecated API is
used. For example, an API deprecated in 0.2 can be removed in 0.3.

From **1.0** onward, Ragfold follows semantic versioning. Patches fix bugs,
minor releases add compatible features, and breaking changes require a
major release. Keep a deprecated API available with a `DeprecationWarning`
for at least one full minor release before removal.

Warnings should identify the replacement and earliest removal version.
Run downstream tests with `-W default::DeprecationWarning` to see them.

## Changing the API

Update the module's `__all__`, the [public name snapshot](../tests/test_public_api.py)
and the [changelog](../CHANGELOG.md) together. Document the migration path
for deprecated imports and extras. Keep the base install dependency-free
and use only permissively licensed dependencies in extras.
