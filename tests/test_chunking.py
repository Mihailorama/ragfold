import json
import sys
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path

import pytest

from ragfold import Chunk, EngineRouter, MarkdownChunker
from ragfold.engines import TextRagEngine
from ragfold.preprocessing import RecursiveChunker

requires_chunking = pytest.mark.skipif(
    find_spec("langchain_text_splitters") is None, reason="requires ragfold[chunking]"
)


def test_recursive_chunks_have_stable_ids_and_normalized_hashes() -> None:
    legacy = Chunk("d", "text", 0, {"source": "test"})
    assert legacy.start is legacy.end is None
    assert legacy.heading_path == ()
    chunk = RecursiveChunker().chunk("  café\t au\n lait ", "d")[0]
    assert chunk.id == "d:0"
    assert chunk.content_hash == sha256("café au lait".encode()).hexdigest()


def test_markdown_chunker_without_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "langchain_text_splitters", None)
    chunker = MarkdownChunker()
    assert not chunker.is_available()
    with pytest.raises(NotImplementedError, match=r"ragfold\[chunking\]"):
        chunker.chunk("text")


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (4, -1), (4, 4)])
def test_invalid_window(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        MarkdownChunker(size, overlap)


@requires_chunking
def test_markdown_chunker_keeps_heading_path_and_offsets() -> None:
    text = "# Title\n\n## First\n\ncafé  au lait\n\n## Second\n\ncafé  au lait"
    chunker = MarkdownChunker()
    assert chunker.is_available()
    chunks = chunker.chunk(text, "d")
    assert chunks == chunker.chunk(text, "d")
    assert [c.id for c in chunks] == [f"d:{i}" for i in range(len(chunks))]
    assert [c.heading_path for c in chunks if "café" in c.text] == [
        ("Title", "First"),
        ("Title", "Second"),
    ]
    for chunk in chunks:
        assert chunk.start is not None and chunk.end is not None
        assert text[chunk.start : chunk.end] == chunk.text
        assert chunk.text.count("## ") <= 1
        assert chunk.content_hash == sha256(" ".join(chunk.text.split()).encode()).hexdigest()
    edited = chunker.chunk(text.replace("café", "tea", 1), "d")
    assert [
        c.heading_path
        for c, e in zip(chunks, edited, strict=True)
        if c.content_hash != e.content_hash
    ] == [("Title", "First")]


@requires_chunking
def test_custom_length_and_plain_text_overlap() -> None:
    chunker = MarkdownChunker(3, 0, length_function=lambda text: len(text.split()))
    chunks = chunker.chunk("one two three four five six")
    assert [c.text for c in chunks] == ["one two three", "four five six"]
    assert all(c.heading_path == () for c in chunks)
    assert chunker.chunk("   \n\t") == chunker.chunk("") == []
    repeated = MarkdownChunker(4, 1).chunk("x" * 10)
    assert [(c.start, c.end) for c in repeated] == [(0, 4), (3, 7), (6, 10)]


@requires_chunking
def test_token_overlap_uses_character_offsets() -> None:
    text = "one two three four five"
    chunker = MarkdownChunker(3, 1, length_function=lambda s: len(s.split()))
    first, second = chunker.chunk(text)
    assert first.text == "one two three"
    assert second.text == "three four five"
    assert (second.start, second.end) == (text.index("three"), len(text))


@requires_chunking
@pytest.mark.parametrize(
    "block", ["```py\n## comment\n    a = 1\n```", "| name |\n| ---- |\n| Ada  |"]
)
def test_fitting_markdown_blocks_stay_whole(block: str) -> None:
    text = f"#### Title\nSome introductory text\n{block}\nSome trailing text"
    chunks = MarkdownChunker(len(block), 0, headers=("##", "####")).chunk(text)
    assert any(block == c.text and c.heading_path == ("Title",) for c in chunks)
    assert all(len(c.text) <= len(block) for c in chunks)


@requires_chunking
def test_oversized_table_splits_between_rows() -> None:
    rows = ["| key |", "| --- |", "| 123 |", "| 456 |"]
    chunks = MarkdownChunker(len(rows[0]), 0).chunk("\n".join(rows))
    assert [c.text for c in chunks] == rows


@requires_chunking
async def test_markdown_chunker_compare_examples() -> None:
    router = EngineRouter([TextRagEngine()], chunker=MarkdownChunker())
    corpus = json.loads(Path("examples/corpus.json").read_text(encoding="utf-8"))
    queries = json.loads(Path("examples/queries.json").read_text(encoding="utf-8"))
    results = (await router.compare(corpus, queries))["text-rag"]
    assert len(results) == len(queries)
    assert all(r.passages and r.metadata["chunker"] == "MarkdownChunker" for r in results)
