"""Pre-retrieval document chunking stages."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from hashlib import sha256
from importlib.util import find_spec
from typing import Any, Protocol


@dataclass(frozen=True)
class Chunk:
    document_id: str
    text: str
    index: int
    metadata: dict[str, Any] = field(default_factory=dict)
    start: int | None = None
    end: int | None = None
    content_hash: str | None = None
    heading_path: tuple[str, ...] = ()

    @property
    def id(self) -> str:
        return f"{self.document_id}:{self.index}"


def _content_hash(text: str) -> str:
    return sha256(" ".join(text.split()).encode()).hexdigest()


def _validate_window(chunk_size: int, chunk_overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")


class Chunker(Protocol):
    def is_available(self) -> bool: ...

    def chunk(self, text: str, document_id: str = "doc", **kwargs: Any) -> list[Chunk]: ...


class RecursiveChunker:
    """Small no-dependency word-window chunker for core tests and examples."""

    def __init__(self, chunk_size: int = 300, chunk_overlap: int = 50) -> None:
        _validate_window(chunk_size, chunk_overlap)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def is_available(self) -> bool:
        return True

    def chunk(self, text: str, document_id: str = "doc", **kwargs: Any) -> list[Chunk]:
        words = text.split()
        if not words:
            return []
        chunks: list[Chunk] = []
        step = self.chunk_size - self.chunk_overlap
        start = 0
        index = 0
        while start < len(words):
            window = words[start : start + self.chunk_size]
            part = " ".join(window)
            chunks.append(
                Chunk(
                    document_id=document_id,
                    text=part,
                    index=index,
                    metadata={"chunk_size": len(window), "strategy": "recursive"},
                    content_hash=_content_hash(part),
                )
            )
            index += 1
            start += step
        return chunks


_MARKDOWN_BLOCK = re.compile(
    r"^[ \t]*(```+|~~~+).*\n(?s:.*?)^[ \t]*\1[ \t]*\r?$"
    r"|^[^|\n]*\|.*(?:\n[^|\n]*\|.*)+",
    re.MULTILINE,
)


def _blocks(text: str) -> Iterator[tuple[int, str]]:
    """Keep fences and pipe tables separate from surrounding prose."""
    cursor = 0
    for match in _MARKDOWN_BLOCK.finditer(text):
        yield cursor, text[cursor : match.start()]
        yield match.start(), match.group()
        cursor = match.end()
    yield cursor, text[cursor:]


class MarkdownChunker:
    """Split Markdown sections with character offsets and an injectable token counter."""

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        *,
        length_function: Callable[[str], int] = len,
        headers: tuple[str, ...] = ("#", "##", "###"),
    ) -> None:
        _validate_window(chunk_size, chunk_overlap)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.length_function = length_function
        self.headers = headers

    def is_available(self) -> bool:
        return find_spec("langchain_text_splitters") is not None

    def _length(self, text: str) -> int:
        try:
            return self.length_function(text)
        except Exception:
            raise ValueError("Chunk length calculation failed") from None

    def _sections(self, text: str) -> Iterator[tuple[int, str, tuple[str, ...]]]:
        from langchain_text_splitters import MarkdownHeaderTextSplitter

        splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[(h, h) for h in self.headers],
            strip_headers=False,
            return_each_line=True,
        )
        # LangChain normalizes whitespace. Slice the original lines to retain indentation.
        offsets = [m.start() for m in re.finditer(r"\S.*", text)]
        start = line = 0
        path: tuple[str, ...] = ()
        for part in splitter.split_text(text):
            if part.page_content.split(maxsplit=1)[0] in self.headers:
                boundary = offsets[line]
                if boundary > start:
                    yield start, text[start:boundary], path
                start = boundary
                path = tuple(part.metadata.values())
            line += sum(bool(s.strip()) for s in part.page_content.split("\n"))
        yield start, text[start:], path

    def _split_block(
        self, block: str, split: Callable[[str], list[str]]
    ) -> Iterator[tuple[int | None, str]]:
        content = block.strip()
        if not content:
            return
        if self._length(content) <= self.chunk_size:
            yield block.index(content), content
            return

        # LangChain's start_index subtracts token overlap from a character offset.
        cursor = end = 0
        for part in split(content):
            if self._length(part) > self.chunk_size:
                raise ValueError("Chunk exceeds chunk_size")
            if not self.chunk_overlap or self.length_function is len:
                cursor = max(cursor, end - self.chunk_overlap)
            start = block.find(part, cursor)
            while 0 <= start < end and self._length(block[start:end]) > self.chunk_overlap:
                start = block.find(part, start + 1)
            if start < 0:
                yield None, part
            else:
                cursor = start + 1
                end = start + len(part)
                yield start, part

    def chunk(self, text: str, document_id: str = "doc", **kwargs: Any) -> list[Chunk]:
        if not self.is_available():
            raise NotImplementedError("Markdown chunking requires ragfold[chunking].")
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=self._length,
            keep_separator=False,  # A row at the limit fits without its leading newline.
        )
        chunks: list[Chunk] = []
        for offset, section, path in self._sections(text):
            for base, block in _blocks(section):
                for index, part in self._split_block(block, splitter.split_text):
                    start = offset + base + index if index is not None else None
                    chunks.append(
                        Chunk(
                            document_id,
                            part,
                            len(chunks),
                            start=start,
                            end=start + len(part) if start is not None else None,
                            content_hash=_content_hash(part),
                            heading_path=path,
                        )
                    )
        return chunks


class AdaptiveChunker:
    """Gated adapter for `adaptive-chunking`."""

    def __init__(self, chunker: Chunker | None = None) -> None:
        self.chunker = chunker

    def is_available(self) -> bool:
        return self.chunker is not None

    def chunk(self, text: str, document_id: str = "doc", **kwargs: Any) -> list[Chunk]:
        if self.chunker is None:
            raise NotImplementedError(
                "adaptive-chunking is unavailable. Install ragfold[adaptive-chunking] "
                "and inject a configured chunker before use."
            )
        return self.chunker.chunk(text, document_id=document_id, **kwargs)
