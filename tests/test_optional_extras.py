import sys
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib  # Installed by pytest on Python 3.10.

PROJECT = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]
EXTRAS = PROJECT["optional-dependencies"]


def test_no_copyleft_packages_in_extras() -> None:
    blocked = {
        "psycopg",
        "psycopg-binary",
        "psycopg-c",
        "psycopg2",
        "psycopg2-binary",
        "pymupdf",
        "mineru",
        "surya-ocr",
    }
    for extra, requirements in EXTRAS.items():
        names = {canonicalize_name(Requirement(req).name) for req in requirements}
        assert not names & blocked, (extra, names & blocked)


def test_chunking_is_optional() -> None:
    assert PROJECT["dependencies"] == []
    assert EXTRAS["chunking"] == ["langchain-text-splitters>=1.1,<2"]


def test_pgvector_only_needs_a_driver_for_integration_tests() -> None:
    assert EXTRAS["pgvector"] == []
    for name, requirements in EXTRAS.items():
        packages = {Requirement(req).name for req in requirements}
        assert ("asyncpg" in packages) == (name == "test")


def test_github_rag_optional_extras_are_declared() -> None:
    assert {"lightrag", "rag-anything", "headroom", "cocoindex"} <= EXTRAS.keys()


def test_deprecated_extras_remain_empty_for_one_release() -> None:
    for name in (
        "pixelrag",
        "dse",
        "adaptive-chunking",
        "agentic-file-search",
        "evaluation",
        "promptfoo",
    ):
        assert EXTRAS[name] == []


def test_all_includes_every_non_dev_extra() -> None:
    [requirement] = EXTRAS["all"]
    bundle = Requirement(requirement)
    assert bundle.name == "ragfold"
    assert bundle.extras == EXTRAS.keys() - {"all", "dev", "test"}
