from dataclasses import replace

import pytest

from ragfold import RetrievedPassage, reciprocal_rank_fusion
from ragfold.stores import (
    HybridSearchStore,
    InMemoryVectorStore,
    ScoredChunk,
    StoredChunk,
    TextSearchStore,
    VectorStore,
)


async def test_upsert_replaces_chunk_with_same_id() -> None:
    store = InMemoryVectorStore()
    chunk = StoredChunk("a", "doc", 0, "old", [0.0, 1.0], "h1", "m1")
    await store.upsert([chunk])
    updated = replace(chunk, text="new", vector=[2.0, 0.0], content_hash="h2", embedding_model="m2")
    await store.upsert([updated])

    assert await store.chunk_hashes("doc") == {"a": ("h2", "m2")}
    hits = await store.search_vector([1.0, 0.0], top_k=2)
    assert hits == [
        ScoredChunk("a", "doc", 0, "new", "h2", "m2", score=1.0, scores={"vector": 1.0})
    ]
    assert not hasattr(hits[0], "vector")


@pytest.fixture
async def store() -> InMemoryVectorStore:
    store = InMemoryVectorStore()
    await store.upsert(
        [
            StoredChunk("a", "doc", 0, "alpha", [2.0, 0.0], "h1", "m1", {"source": "web"}),
            StoredChunk("b", "doc", 1, "beta", [0.0, 0.0], "h2", "m2", {"source": "web"}),
            StoredChunk("c", "other", 0, "beta", [8.0, 8.0], "h3", "m1", {"source": None}),
        ]
    )
    return store


async def test_delete_counts_only_removed_chunks(store: InMemoryVectorStore) -> None:
    assert await store.chunk_hashes("doc") == {"a": ("h1", "m1"), "b": ("h2", "m2")}
    assert await store.delete_documents(["doc", "missing", "doc"]) == 2
    assert await store.chunk_hashes("doc") == {}
    assert await store.chunk_hashes("other") == {"c": ("h3", "m1")}
    assert await store.delete_chunks(["a", "c", "c"]) == 1
    assert await store.delete_chunks(["c"]) == 0
    assert await store.search_vector([1.0], top_k=1) == []


async def test_vector_cosine_and_metadata_equality(store: InMemoryVectorStore) -> None:
    hits = await store.search_vector([1.0, 0.0], top_k=2, filter={})
    assert [hit.id for hit in hits] == ["a", "c"]
    assert [hit.score for hit in hits] == pytest.approx([1.0, 2**-0.5])
    hits = await store.search_vector([1.0, 0.0], top_k=3, filter={"source": "web"})
    assert [(hit.id, hit.score) for hit in hits] == [("a", 1.0), ("b", 0.0)]
    assert hits[1].metadata == {"source": "web"}
    assert await store.search_vector([1.0, 0.0], top_k=3, filter={"missing": None}) == []
    assert await store.search_text("beta", top_k=2, filter={"source": "web", "id": "b"}) == []


@pytest.mark.parametrize("k", [60, 10])
async def test_hybrid_fuses_by_chunk_id(store: InMemoryVectorStore, k: int) -> None:
    scope = {"source": "web"}
    vector = await store.search_vector([1.0, 0.0], top_k=2, filter=scope)
    text = await store.search_text("beta", top_k=2, filter=scope)
    assert text[0].id == "b"
    assert text[0].scores["text"] == text[0].score > 0
    expected = reciprocal_rank_fusion(
        [
            [RetrievedPassage(hit.id, hit.text, hit.score, i) for i, hit in enumerate(hits, 1)]
            for hits in (vector, text)
        ],
        k=k,
    )

    options = {} if k == 60 else {"k": k}
    hits = await store.search_hybrid("beta", [1.0, 0.0], top_k=2, filter=scope, **options)
    assert [(hit.id, hit.score) for hit in hits] == [(p.document_id, p.score) for p in expected]
    assert {hit.id for hit in hits} == {"a", "b"}
    assert all(hit.document_id == "doc" and hit.scores["rrf"] == hit.score for hit in hits)
    assert next(hit for hit in hits if hit.id == "b").scores["text"] == text[0].score


async def test_empty_store_supports_all_protocols() -> None:
    store = InMemoryVectorStore()
    assert isinstance(store, VectorStore)
    assert isinstance(store, TextSearchStore)
    assert isinstance(store, HybridSearchStore)
    await store.upsert([])
    assert await store.search_vector([1.0], top_k=1) == []
    assert await store.search_text("word", top_k=1) == []
    assert await store.search_hybrid("word", [1.0], top_k=1) == []


@pytest.mark.parametrize("limit", [0, -1])
async def test_nonpositive_limits(store: InMemoryVectorStore, limit: int) -> None:
    assert await store.search_vector([1.0, 0.0], top_k=limit) == []
    assert await store.search_text("beta", top_k=limit) == []
    assert await store.search_hybrid("beta", [1.0, 0.0], top_k=limit) == []


async def test_dimension_errors_leave_store_unchanged() -> None:
    store = InMemoryVectorStore()
    chunk = StoredChunk("a", "doc", 0, "text", [1.0, 2.0], "hash", "model")
    wrong = replace(chunk, id="b", vector=[1.0])
    with pytest.raises(ValueError, match="dimension.*2.*1"):
        await store.upsert([chunk, wrong])
    assert await store.chunk_hashes("doc") == {}
    await store.upsert([chunk])
    with pytest.raises(ValueError, match="dimension.*2.*1"):
        await store.upsert([replace(chunk, content_hash="changed"), wrong])
    assert await store.chunk_hashes("doc") == {"a": ("hash", "model")}
    with pytest.raises(ValueError, match="dimension.*2.*1"):
        await store.search_vector([1.0], top_k=1, filter={"absent": True})
