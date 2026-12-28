import asyncio
from unittest.mock import AsyncMock, Mock, patch

import pytest

import ragfold
from ragfold.stores import InMemoryVectorStore, ScoredChunk, StoredChunk, VectorStore


@pytest.fixture
async def store() -> InMemoryVectorStore:
    store = InMemoryVectorStore()
    metadata = {"start": 10, "end": 15, "heading_path": ("Cars",), "source": "manual"}
    await store.upsert(
        [
            StoredChunk("a", "doc", 0, "sedan", [1.0, 0.0], "h1", "model", metadata),
            StoredChunk("b", "doc", 1, "car", [0.0, 1.0], "h2", "model"),
        ]
    )
    return store


async def test_hybrid_retriever_returns_keyword_and_semantic_hits(
    store: InMemoryVectorStore,
) -> None:
    encode = AsyncMock(return_value=[[1.0, 0.0]])
    embedder = ragfold.CallableEmbedder(encode, model="model", dimension=2)
    result = await ragfold.Retriever(store=store, embedder=embedder).search("car")

    encode.assert_awaited_once_with(["car"], "query")
    assert isinstance(result, ragfold.RetrievalResult)
    assert result.engine_name == "retriever(hybrid)"
    assert result.query == "car"
    assert result.processing_time_ms >= 0
    assert result.token_cost == 0
    semantic, keyword = result.passages
    assert [(p.document_id, p.rank) for p in result.passages] == [("a", 1), ("b", 2)]
    assert semantic.metadata == {
        "chunk_id": "a",
        "document_id": "doc",
        "source": "manual",
        "start": 10,
        "end": 15,
        "heading_path": ("Cars",),
        "scores": {"vector": 1.0, "text": 0.0, "rrf": semantic.score},
        "embedding_model": "model",
    }
    assert keyword.metadata["scores"]["text"] > 0
    assert keyword.metadata["scores"]["vector"] == 0


async def test_native_hybrid_receives_filter_once(store: InMemoryVectorStore) -> None:
    encode = AsyncMock(return_value=[[1.0, 0.0]])
    embedder = ragfold.CallableEmbedder(encode, model="m", dimension=2)
    scope = {"source": "manual"}
    with patch.object(store, "search_hybrid", wraps=store.search_hybrid) as native:
        result = await ragfold.Retriever(store=store, embedder=embedder).search(
            "car", top_k=2, filter=scope
        )
    native.assert_awaited_once_with("car", [1.0, 0.0], top_k=2, filter=scope)
    assert [p.text for p in result.passages] == ["sedan"]


async def test_fallback_searches_concurrently_and_fuses_by_chunk_id() -> None:
    store = Mock(spec=VectorStore)
    scope = {"source": "manual"}
    encode = AsyncMock(return_value=[[1.0]])
    embedder = ragfold.CallableEmbedder(encode, model="m", dimension=1)

    async def vector_search(*args: object, **kwargs: object) -> list[ScoredChunk]:
        await asyncio.sleep(0)
        store.search_text.assert_awaited_once_with("car", top_k=2, filter=scope)
        return [
            ScoredChunk("a", "doc", 0, "sedan", "h1", "m", score=1.0),
            ScoredChunk("b", "doc", 1, "car", "h2", "m", score=0.5),
        ]

    store.search_vector.side_effect = vector_search
    store.search_text = AsyncMock(
        return_value=[ScoredChunk("b", "doc", 1, "car", "h2", "m", score=3.0)]
    )
    result = await ragfold.Retriever(store=store, embedder=embedder).search(
        "car", top_k=2, filter=scope
    )
    encode.assert_awaited_once_with(["car"], "query")
    store.search_vector.assert_awaited_once_with([1.0], top_k=2, filter=scope)
    both, vector = result.passages
    assert (both.document_id, vector.document_id) == ("b", "a")
    assert both.score == pytest.approx(1 / 62 + 1 / 61)
    assert both.metadata["scores"] == {"vector": 0.5, "text": 3.0, "rrf": both.score}
    assert vector.metadata["scores"] == {"vector": 1.0, "rrf": vector.score}


async def test_failed_fallback_cancels_the_other_search() -> None:
    store = Mock(spec=VectorStore)
    pending: asyncio.Future[list[ScoredChunk]] = asyncio.get_running_loop().create_future()

    async def text_search(*args: object, **kwargs: object) -> list[ScoredChunk]:
        return await pending

    store.search_text = AsyncMock(side_effect=text_search)
    store.search_vector.side_effect = ValueError("dimension")
    embedder = ragfold.CallableEmbedder(AsyncMock(return_value=[[1.0]]), model="m", dimension=1)
    with pytest.raises(ValueError, match="dimension"):
        await ragfold.Retriever(store=store, embedder=embedder).search("car")
    assert pending.cancelled()


async def test_text_search_needs_no_embedding(store: InMemoryVectorStore) -> None:
    encode = AsyncMock()
    embedder = ragfold.CallableEmbedder(encode, model="m", dimension=2)
    result = await ragfold.Retriever(store=store, mode="text", embedder=embedder).search(
        "car", top_k=1
    )
    encode.assert_not_awaited()
    assert result.engine_name == "retriever(text)"
    assert [p.text for p in result.passages] == ["car"]


async def test_vector_reranks_candidates_before_limiting(store: InMemoryVectorStore) -> None:
    encode = AsyncMock(return_value=[[1.0, 0.0]])
    embedder = ragfold.CallableEmbedder(encode, model="m", dimension=2)
    reranker = Mock()
    reranker.rerank = AsyncMock(side_effect=lambda query, passages, **kw: passages[::-1])
    retriever = ragfold.Retriever(
        store=store, embedder=embedder, mode="vector", candidates=2, reranker=reranker
    )
    with patch.object(store, "search_vector", wraps=store.search_vector) as search:
        result = await retriever.search("car", top_k=1, filter={})
    search.assert_awaited_once_with([1.0, 0.0], top_k=2, filter={})
    reranker.rerank.assert_awaited_once()
    query, candidates = reranker.rerank.await_args.args
    assert query == "car"
    assert [p.text for p in candidates] == ["sedan", "car"]
    assert result.engine_name == "retriever(vector)"
    assert [(p.text, p.rank) for p in result.passages] == [("car", 1)]


async def test_empty_search_skips_all_stages() -> None:
    store = Mock(spec=VectorStore)
    embedder = Mock(spec=ragfold.Embedder)
    reranker = Mock()
    retriever = ragfold.Retriever(
        store=store, embedder=embedder, mode="vector", reranker=reranker
    )
    for query, limit in [("", 1), ("  ", 2), ("car", 0), ("car", -1)]:
        assert (await retriever.search(query, top_k=limit)).passages == []
    embedder.embed.assert_not_called()
    store.search_vector.assert_not_called()
    reranker.rerank.assert_not_called()


def test_invalid_configuration() -> None:
    store = Mock(spec=VectorStore)
    with pytest.raises(ValueError, match="embedder"):
        ragfold.Retriever(store=store, mode="vector")
    with pytest.raises(ValueError, match="text"):
        ragfold.Retriever(store=store, mode="text")
    with pytest.raises(ValueError, match="hybrid"):
        ragfold.Retriever(store=store, embedder=Mock(spec=ragfold.Embedder))
    with pytest.raises(ValueError, match="candidates"):
        ragfold.Retriever(store=InMemoryVectorStore(), mode="text", candidates=0)


async def test_store_engine_compares_the_persistent_index(store: InMemoryVectorStore) -> None:
    engine = ragfold.StoreEngine(ragfold.Retriever(store=store, mode="text"))
    assert isinstance(engine, ragfold.RagEngine)
    assert engine.capabilities.vector_store
    compared = await ragfold.EngineRouter([engine]).compare(
        ["other corpus"], ["car"], top_k=1, filter={"source": "manual"}
    )
    result = compared[engine.name][0]
    assert result.engine_name == engine.name == "retriever(text)"
    assert result.metadata["corpus_ignored"] is True
    assert [p.text for p in result.passages] == ["sedan"]
