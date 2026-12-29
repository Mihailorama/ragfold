"""Async retrieval from an existing chunk index."""

from __future__ import annotations

import asyncio
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from ragfold.embeddings import Embedder
from ragfold.engines.base import (
    CorpusInput,
    EngineCapabilities,
    RagEngine,
    RetrievalResult,
    RetrievedPassage,
)
from ragfold.fusion import reciprocal_rank_fusion
from ragfold.stores import HybridSearchStore, ScoredChunk, TextSearchStore, VectorStore


class _Reranker(Protocol):
    async def rerank(
        self, query: str, passages: Sequence[RetrievedPassage], *, top_n: int | None = None
    ) -> list[RetrievedPassage]: ...


def _passages(hits: list[ScoredChunk]) -> list[RetrievedPassage]:
    # Fusion keys on passage.document_id, so keep chunks of one document distinct.
    return [
        RetrievedPassage(
            document_id=hit.id,
            text=hit.text,
            score=hit.score,
            rank=rank,
            metadata={
                "start": None,
                "end": None,
                "heading_path": (),
                **hit.metadata,
                "chunk_id": hit.id,
                "document_id": hit.document_id,
                "scores": hit.scores.copy(),
                "embedding_model": hit.embedding_model,
            },
        )
        for rank, hit in enumerate(hits, 1)
    ]


def _fuse(vector: list[ScoredChunk], text: list[ScoredChunk], limit: int) -> list[RetrievedPassage]:
    rankings = {"vector": _passages(vector), "text": _passages(text)}
    scores: dict[str, dict[str, float]] = defaultdict(dict)
    for method, passages in rankings.items():
        for passage in passages:
            scores[passage.document_id][method] = passage.score
    fused = reciprocal_rank_fusion(rankings)[:limit]
    for passage in fused:
        passage.metadata["scores"] = {**scores[passage.document_id], "rrf": passage.score}
    return fused


@dataclass(frozen=True, kw_only=True)
class Retriever:
    """Search a caller-supplied store, optionally reranking up to `candidates` hits."""

    store: VectorStore
    embedder: Embedder | None = None
    reranker: _Reranker | None = None
    mode: Literal["vector", "text", "hybrid"] = "hybrid"
    candidates: int = 40

    def __post_init__(self) -> None:
        if self.mode not in ("vector", "text", "hybrid"):
            raise ValueError("Search mode must be vector, text or hybrid")
        if self.candidates < 1:
            raise ValueError("candidates must be positive")
        if self.mode != "text" and self.embedder is None:
            raise ValueError("Vector and hybrid search require an embedder")
        if self.mode == "text" and not isinstance(self.store, TextSearchStore):
            raise ValueError("Store does not support text search")
        if self.mode == "hybrid" and not isinstance(
            self.store, (HybridSearchStore, TextSearchStore)
        ):
            raise ValueError("Hybrid search requires native hybrid or text search")

    async def _search(
        self, query: str, limit: int, filter: Mapping[str, Any] | None
    ) -> list[RetrievedPassage]:
        if self.mode == "text":
            assert isinstance(self.store, TextSearchStore)
            return _passages(await self.store.search_text(query, top_k=limit, filter=filter))

        assert self.embedder is not None
        (vector,) = await self.embedder.embed([query], input_type="query")
        if self.mode == "vector":
            return _passages(await self.store.search_vector(vector, top_k=limit, filter=filter))
        if isinstance(self.store, HybridSearchStore):
            hits = await self.store.search_hybrid(query, vector, top_k=limit, filter=filter)
            return _passages(hits)

        assert isinstance(self.store, TextSearchStore)
        searches = (
            asyncio.create_task(self.store.search_vector(vector, top_k=limit, filter=filter)),
            asyncio.create_task(self.store.search_text(query, top_k=limit, filter=filter)),
        )
        try:
            vector_hits, text_hits = await asyncio.gather(*searches)
        except BaseException:
            # Neither search may outlive the caller's transaction.
            for task in searches:
                task.cancel()
            await asyncio.gather(*searches, return_exceptions=True)
            raise
        return _fuse(vector_hits, text_hits, limit)

    async def search(
        self, query: str, *, top_k: int = 8, filter: Mapping[str, Any] | None = None
    ) -> RetrievalResult:
        """Return at most top_k passages matching the store's metadata filter."""
        start = time.perf_counter()
        passages = []
        if query.strip() and top_k > 0:
            limit = self.candidates if self.reranker is not None else top_k
            passages = await self._search(query, limit, filter)
            if self.reranker is not None and passages:
                passages = await self.reranker.rerank(query, passages, top_n=top_k)
                for rank, passage in enumerate(passages, 1):
                    passage.rank = rank
        return RetrievalResult(
            engine_name=f"retriever({self.mode})",
            query=query,
            passages=passages[:top_k],
            processing_time_ms=int((time.perf_counter() - start) * 1000),
        )


class StoreEngine(RagEngine):
    """Adapt a persistent index for comparisons, ignoring the supplied corpus."""

    def __init__(self, retriever: Retriever) -> None:
        self.retriever = retriever

    @property
    def name(self) -> str:
        return f"retriever({self.retriever.mode})"

    @property
    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            retrieval_method=self.retriever.mode,
            vector_store=True,
            rerank=self.retriever.reranker is not None,
        )

    def is_available(self) -> bool:
        return True

    async def retrieve(
        self, corpus: CorpusInput, query: str, top_k: int = 5, **kwargs: Any
    ) -> RetrievalResult:
        result = await self.retriever.search(query, top_k=top_k, filter=kwargs.get("filter"))
        result.metadata["corpus_ignored"] = True
        return result
