"""In-memory reference store for small corpora."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from ragfold.engines._text import rank_passages, tokenize
from ragfold.engines.base import DocumentChunk, RetrievedPassage
from ragfold.engines.bm25 import BM25Engine
from ragfold.fusion import reciprocal_rank_fusion
from ragfold.stores.base import ScoredChunk, StoredChunk


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return sum(a * b for a, b in zip(left, right, strict=True)) / (left_norm * right_norm)


class InMemoryVectorStore:
    """Rank filtered chunks by cosine similarity, BM25 or reciprocal rank fusion."""

    def __init__(self) -> None:
        self._chunks: dict[str, StoredChunk] = {}

    async def clear(self) -> None:
        self._chunks.clear()

    @staticmethod
    def _check_dimension(vector: Sequence[float], expected: int) -> None:
        if len(vector) != expected:
            raise ValueError(f"Vector dimension: expected {expected}, got {len(vector)}")

    async def upsert(self, chunks: Sequence[StoredChunk]) -> None:
        if not chunks:
            return
        expected = len(next(iter(self._chunks.values()), chunks[0]).vector)
        for chunk in chunks:
            self._check_dimension(chunk.vector, expected)
        for chunk in chunks:
            self._chunks[chunk.id] = replace(
                chunk, vector=chunk.vector.copy(), metadata=chunk.metadata.copy()
            )

    async def delete_documents(self, document_ids: Sequence[str]) -> int:
        ids = set(document_ids)
        chunk_ids = [c.id for c in self._chunks.values() if c.document_id in ids]
        return await self.delete_chunks(chunk_ids)

    async def delete_chunks(self, chunk_ids: Sequence[str]) -> int:
        before = len(self._chunks)
        for chunk_id in chunk_ids:
            self._chunks.pop(chunk_id, None)
        return before - len(self._chunks)

    async def chunk_hashes(self, document_id: str) -> dict[str, tuple[str, str]]:
        return {
            c.id: (c.content_hash, c.embedding_model)
            for c in self._chunks.values()
            if c.document_id == document_id
        }

    def _corpus(self, filter: Mapping[str, Any] | None) -> list[DocumentChunk]:
        # Fusion deduplicates by passage ID, so use chunk IDs even within one document.
        return [
            DocumentChunk(c.id, c.text)
            for c in self._chunks.values()
            if not filter or all(k in c.metadata and c.metadata[k] == v for k, v in filter.items())
        ]

    def _vector_ranking(
        self, corpus: list[DocumentChunk], vector: Sequence[float], top_k: int
    ) -> list[RetrievedPassage]:
        if self._chunks:
            self._check_dimension(vector, len(next(iter(self._chunks.values())).vector))
        scores = [_cosine(vector, self._chunks[c.id].vector) for c in corpus]
        return rank_passages(corpus, scores, top_k)

    def _text_ranking(
        self, corpus: list[DocumentChunk], query: str, top_k: int
    ) -> list[RetrievedPassage]:
        # Keep reference scores independent of the optional rank_bm25 installation.
        scores = BM25Engine()._python_scores([tokenize(c.text) for c in corpus], tokenize(query))
        return rank_passages(corpus, scores, top_k)

    def _result(self, hit: RetrievedPassage, **scores: float) -> ScoredChunk:
        chunk = self._chunks[hit.document_id]
        return ScoredChunk(
            id=chunk.id,
            document_id=chunk.document_id,
            chunk_index=chunk.chunk_index,
            text=chunk.text,
            content_hash=chunk.content_hash,
            embedding_model=chunk.embedding_model,
            metadata=chunk.metadata.copy(),
            score=hit.score,
            scores=scores,
        )

    async def search_vector(
        self, vector: Sequence[float], *, top_k: int, filter: Mapping[str, Any] | None = None
    ) -> list[ScoredChunk]:
        hits = self._vector_ranking(self._corpus(filter), vector, top_k)
        return [self._result(hit, vector=hit.score) for hit in hits]

    async def search_text(
        self, query: str, *, top_k: int, filter: Mapping[str, Any] | None = None
    ) -> list[ScoredChunk]:
        hits = self._text_ranking(self._corpus(filter), query, top_k)
        return [self._result(hit, text=hit.score) for hit in hits]

    async def search_hybrid(
        self,
        query: str,
        vector: Sequence[float],
        *,
        top_k: int,
        k: int = 60,
        filter: Mapping[str, Any] | None = None,
    ) -> list[ScoredChunk]:
        corpus = self._corpus(filter)
        rankings = {
            "vector": self._vector_ranking(corpus, vector, top_k),
            "text": self._text_ranking(corpus, query, top_k),
        }
        scores: dict[str, dict[str, float]] = defaultdict(dict)
        for method, hits in rankings.items():
            for hit in hits:
                scores[hit.document_id][method] = hit.score
        fused = reciprocal_rank_fusion(rankings, k=k)
        return [
            self._result(hit, rrf=hit.score, **scores[hit.document_id])
            for hit in fused[: max(0, top_k)]
        ]
