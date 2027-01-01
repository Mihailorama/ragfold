import subprocess
import sys
from pathlib import Path

from ragfold.engines import DEFAULT_ENGINE_NAMES

ROOT = Path(__file__).resolve().parents[1]


def test_readme_first_python_example() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    example, rest = readme.split("```python\n", 1)[1].split("```", 1)
    # Use this checkout without optional packages or an editable install.
    output = subprocess.check_output(
        [sys.executable, "-ES", "-c", example], cwd=ROOT / "src", text=True
    )
    expected = rest.split("```", 2)[1]
    assert expected == "text\n" + output


def test_readme_contains_engine_matrix_and_every_engine():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    assert "## Engine Comparison" in readme
    assert "## How to Choose" in readme
    assert "## Why Ragfold" in readme
    assert "## Install Extras" in readme
    for engine_name in DEFAULT_ENGINE_NAMES:
        assert engine_name in readme


def test_benchmark_docs_describe_methodology_costs_and_datasets():
    docs = (ROOT / "docs" / "benchmarks.md").read_text(encoding="utf-8")

    assert "## Methodology" in docs
    assert "## Dataset Matrix" in docs
    assert "## Cost per 1K Queries" in docs
    assert "research-based estimate" in docs


def test_contributor_agent_changelog_and_rules_are_present():
    for relative_path in [
        "CONTRIBUTING.md",
        "CHANGELOG.md",
        "AGENTS.md",
        "CLAUDE.md",
        "docs/conventions/golden-rules.md",
    ]:
        content = (ROOT / relative_path).read_text(encoding="utf-8")
        assert "TDD" in content or "Test" in content
        assert "Never push" in content or "Do not push" in content


def test_ci_matrix_is_light_and_cross_platform():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

    assert "ubuntu-latest" in ci
    assert "macos-latest" in ci
    assert "windows-latest" in ci
    matrix = next(line for line in ci.splitlines() if "python-version: [" in line)
    for version in ("3.10", "3.11", "3.12", "3.13"):
        assert f'"{version}"' in matrix
    assert 'pip install -e ".[dev]"' in ci
    assert 'pytest -m "not slow"' in ci
