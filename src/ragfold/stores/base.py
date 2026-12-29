"""Contracts for storing and searching embedded chunks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class StoredChunk:
    id: str
    document_id: str
    chunk_index: int
    text: str
    vector: list[float]
    content_hash: str
    embedding_model: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ScoredChunk:
    id: str
    document_id: str
    chunk_index: int
    text: str
    content_hash: str
    embedding_model: str
    metadata: dict[str, Any] = field(default_factory=dict)
    score: float = 0.0
    scores: dict[str, float] = field(default_factory=dict)


@runtime_checkable
class VectorStore(Protocol):
    """Upsert by chunk ID. Deletes count removed chunks. Filters match all metadata keys."""

    async def upsert(self, chunks: Sequence[StoredChunk]) -> None: ...

    async def delete_documents(self, document_ids: Sequence[str]) -> int: ...

    async def delete_chunks(self, chunk_ids: Sequence[str]) -> int: ...

    async def chunk_hashes(self, document_id: str) -> dict[str, tuple[str, str]]:
        """Map chunk ID to (content hash, embedding model)."""
        ...

    async def search_vector(
        self, vector: Sequence[float], *, top_k: int, filter: Mapping[str, Any] | None = None
    ) -> list[ScoredChunk]: ...


@runtime_checkable
class TextSearchStore(Protocol):
    async def search_text(
        self, query: str, *, top_k: int, filter: Mapping[str, Any] | None = None
    ) -> list[ScoredChunk]: ...


@runtime_checkable
class HybridSearchStore(Protocol):
    async def search_hybrid(
        self,
        query: str,
        vector: Sequence[float],
        *,
        top_k: int,
        k: int = 60,
        filter: Mapping[str, Any] | None = None,
    ) -> list[ScoredChunk]: ...
