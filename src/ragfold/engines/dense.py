"""Dense retrieval adapters over the ragfold VectorStore interface."""

from __future__ import annotations

import importlib.util
import os
import time
from hashlib import sha256
from typing import Any, Protocol

from ragfold.engines.base import (
    CorpusInput,
    DocumentChunk,
    EngineCapabilities,
    RagEngine,
    RetrievalResult,
    RetrievedPassage,
    normalize_corpus,
)
from ragfold.stores import InMemoryVectorStore, ScoredChunk, StoredChunk, VectorStore
from ragfold.stores._legacy import VectorRecord
from ragfold.stores._legacy import VectorStore as LegacyVectorStore


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> list[list[float]]: ...


async def _search_vectors(
    store: VectorStore | LegacyVectorStore,
    model: Embedder,
    model_name: str,
    chunks: list[DocumentChunk],
    query: str,
    top_k: int,
) -> list[RetrievedPassage]:
    vectors = model.encode([c.text for c in chunks])
    query_vector = list(model.encode([query])[0])
    pairs = zip(chunks, vectors, strict=True)
    matches: list[ScoredChunk] | list[VectorRecord]
    if isinstance(store, VectorStore):
        if isinstance(store, InMemoryVectorStore):
            await store.clear()
        await store.upsert(
            [
                StoredChunk(
                    id=c.id,
                    document_id=c.metadata.get("source_document_id", c.id),
                    chunk_index=c.metadata.get("chunk_index", 0),
                    text=c.text,
                    vector=list(vector),
                    content_hash=sha256(c.text.encode()).hexdigest(),
                    embedding_model=model_name,
                    metadata=c.metadata,
                )
                for c, vector in pairs
            ]
        )
        matches = await store.search_vector(query_vector, top_k=top_k)
    else:
        if hasattr(store, "clear"):
            store.clear()
        store.add([VectorRecord(c.id, list(vector), c.text, c.metadata) for c, vector in pairs])
        matches = store.query(query_vector, top_k=top_k)
    return [
        RetrievedPassage(hit.id, hit.text, hit.score, rank, hit.metadata)
        for rank, hit in enumerate[ScoredChunk | VectorRecord](matches, start=1)
    ]


class _DenseVectorEngine(RagEngine):
    engine_name = "dense"
    package_name = ""

    def __init__(
        self,
        model: Embedder | None = None,
        vector_store: VectorStore | LegacyVectorStore | None = None,
    ) -> None:
        self.model = model
        self.vector_store = vector_store if vector_store is not None else InMemoryVectorStore()

    @property
    def name(self) -> str:
        return self.engine_name

    @property
    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            modality="text",
            retrieval_method="dense",
            ocr_free=True,
            local=True,
            vector_store=True,
            license="varies",
            speed="medium",
            cost="free",
        )

    def is_available(self) -> bool:
        return self.model is not None or bool(
            self.package_name and importlib.util.find_spec(self.package_name)
        )

    def _get_model(self) -> Embedder:
        if self.model is None:
            raise NotImplementedError(
                f"Engine '{self.name}' unavailable: install ragfold[{self.name}] or inject a model."
            )
        return self.model

    async def retrieve(
        self,
        corpus: CorpusInput,
        query: str,
        top_k: int = 5,
        **kwargs: Any,
    ) -> RetrievalResult:
        start = time.perf_counter()
        passages = await _search_vectors(
            self.vector_store, self._get_model(), self.name, normalize_corpus(corpus), query, top_k
        )
        return RetrievalResult(
            engine_name=self.name,
            query=query,
            passages=passages,
            metadata={"method": "dense", "vector_store": self.vector_store.__class__.__name__},
            processing_time_ms=int((time.perf_counter() - start) * 1000),
        )


class SentenceTransformersEngine(_DenseVectorEngine):
    engine_name = "sentence-transformers"
    package_name = "sentence_transformers"

    def _get_model(self) -> Embedder:
        if self.model is not None:
            return self.model
        raise NotImplementedError(
            "Engine 'sentence-transformers' unavailable: install ragfold[sentence-transformers] "
            "and inject or initialize a local model."
        )


class _SaaSDenseEngine(_DenseVectorEngine):
    env_var = ""
    extra_name = ""

    @property
    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            modality="text",
            retrieval_method="dense",
            ocr_free=True,
            local=False,
            saas=True,
            vector_store=True,
            requires_api_key=True,
            license="commercial terms",
            speed="fast",
            cost="paid",
        )

    def is_available(self) -> bool:
        return self.model is not None or bool(os.getenv(self.env_var))

    def ensure_available(self) -> None:
        if not self.is_available():
            raise NotImplementedError(
                f"Engine '{self.name}' unavailable: install ragfold[{self.extra_name}] and set "
                f"{self.env_var} or inject a client/model."
            )

    def _get_model(self) -> Embedder:
        if self.model is not None:
            return self.model
        self.ensure_available()
        raise NotImplementedError(
            f"Engine '{self.name}' is gated for real SaaS inference; "
            "inject a model/client in tests."
        )


class OpenAIEmbedEngine(_SaaSDenseEngine):
    engine_name = "openai"
    env_var = "OPENAI_API_KEY"
    extra_name = "openai"


class CohereEmbedEngine(_SaaSDenseEngine):
    engine_name = "cohere-embed"
    env_var = "COHERE_API_KEY"
    extra_name = "cohere"


class VoyageEmbedEngine(_SaaSDenseEngine):
    engine_name = "voyage"
    env_var = "VOYAGE_API_KEY"
    extra_name = "voyage"
