# Releasing ragfold to PyPI

The GitHub workflow publishes to the existing [ragfold project on PyPI](https://pypi.org/project/ragfold/)
using trusted publishing.

## Check the publisher

Verify that the existing PyPI project trusts `publish.yml` in
`mihailorama/ragfold` with the GitHub environment `pypi`.
Check that the environment exists in the repository settings.

## Cutting a release

1. Set the version in `pyproject.toml`. Move the changes in `CHANGELOG.md` under
   the new version and leave an empty `[Unreleased]` heading above it.
   On release day, replace `unreleased` beside the version with the date in
   `YYYY-MM-DD` format.
2. Check the distributions locally.

   ```bash
   pip install build twine
   python -m build
   twine check dist/*
   ```

3. Commit, tag (`git tag v0.2.0`), and push the tag.
4. Create a GitHub release from the tag. Publishing the release triggers the
   workflow, which builds the sdist and wheel and uploads them to PyPI.

The `workflow_dispatch` trigger runs the build job only (a dry run that
produces the distributions as a downloadable artifact without publishing).
