"""Update the snapshot and CHANGELOG.md together for public API changes."""

from importlib import import_module
from importlib.metadata import version
from inspect import iscoroutinefunction, signature

import pytest

import ragfold
from ragfold.stores import PgVectorStore

PUBLIC_API = {
    "ragfold": {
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
        "RetrievalResult",
        "RetrievedPassage",
        "Retriever",
        "StoreEngine",
        "TuneResult",
        "delete_document",
        "ingest_document",
        "reciprocal_rank_fusion",
        "tune_rrf_weights",
    },
    "ragfold.engines": {
        "AgenticFileSearchEngine",
        "BM25Engine",
        "CohereEmbedEngine",
        "ColPaliEngine",
        "ColQwen2Engine",
        "DEFAULT_ENGINE_NAMES",
        "DSEEngine",
        "DocumentChunk",
        "EngineCapabilities",
        "EngineRouter",
        "HaystackEngine",
        "LightRAGEngine",
        "LlamaIndexEngine",
        "OpenAIEmbedEngine",
        "PixelRAGEngine",
        "RAGAnythingEngine",
        "RagAnswer",
        "RagEngine",
        "RetrievalResult",
        "RetrievedPassage",
        "SentenceTransformersEngine",
        "TextRagEngine",
        "TxtAIEngine",
        "VoyageEmbedEngine",
        "WeMMEmbeddingEngine",
        "build_default_router",
    },
    "ragfold.evaluation": {
        "Dataset",
        "EvaluationReport",
        "EvaluationRunner",
        "QueryExample",
        "load_json_dataset",
        "load_vidore_slice",
    },
    "ragfold.rerankers": {"BaseReranker", "CohereReranker", "CrossEncoderReranker"},
    "ragfold.stores": {
        "AsyncConnection",
        "HybridSearchStore",
        "InMemoryVectorStore",
        "PgVectorStore",
        "PgVectorTable",
        "ScoredChunk",
        "StoredChunk",
        "TextSearchStore",
        "VectorStore",
        "create_statements",
        "drop_statements",
    },
}


@pytest.mark.parametrize("module_name", PUBLIC_API)
def test_public_names(module_name: str) -> None:
    module = import_module(module_name)
    assert sorted(module.__all__) == sorted(PUBLIC_API[module_name])
    for name in module.__all__:
        assert hasattr(module, name), name


def test_pgvector_hybrid_api() -> None:
    method = PgVectorStore.search_hybrid
    assert iscoroutinefunction(method)
    assert list(signature(method).parameters) == [
        "self",
        "query",
        "vector",
        "top_k",
        "k",
        "candidates",
        "weights",
        "filter",
    ]


def test_version_matches_installed_distribution() -> None:
    assert ragfold.__version__ == version("ragfold")
