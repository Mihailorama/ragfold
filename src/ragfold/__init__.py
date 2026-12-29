"""RAG and information-extraction engine aggregation toolkit."""

from __future__ import annotations

from importlib import metadata as _metadata

from ragfold.embeddings import CallableEmbedder, Embedder
from ragfold.engines.base import (
    DocumentChunk,
    EngineCapabilities,
    RagAnswer,
    RagEngine,
    RetrievalResult,
    RetrievedPassage,
)
from ragfold.engines.router import EngineRouter
from ragfold.fusion import reciprocal_rank_fusion
from ragfold.fusion_tuning import TuneResult, tune_rrf_weights
from ragfold.ingest import IngestReport, delete_document, ingest_document
from ragfold.preprocessing import Chunk, MarkdownChunker
from ragfold.retriever import Retriever, StoreEngine

__all__ = [
    "CallableEmbedder",
    "Chunk",
    "DocumentChunk",
    "Embedder",
    "EngineCapabilities",
    "EngineRouter",
    "IngestReport",
    "MarkdownChunker",
    "RagAnswer",
    "RagEngine",
    "RetrievedPassage",
    "RetrievalResult",
    "Retriever",
    "StoreEngine",
    "TuneResult",
    "delete_document",
    "ingest_document",
    "reciprocal_rank_fusion",
    "tune_rrf_weights",
]

try:
    __version__ = _metadata.version("ragfold")
except _metadata.PackageNotFoundError:  # Source checkout without an installed distribution.
    __version__ = "0+unknown"
