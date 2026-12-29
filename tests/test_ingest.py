from functools import partial
from unittest.mock import Mock, patch

import pytest

import ragfold
from ragfold.preprocessing import RecursiveChunker
from ragfold.stores import InMemoryVectorStore

CHUNKER = RecursiveChunker(chunk_size=2, chunk_overlap=0)


@pytest.fixture
def embedder() -> Mock:
    fake = Mock(spec=ragfold.Embedder, model="m1", dimension=1)
    fake.embed.side_effect = lambda texts, *, input_type: [[float(len(t))] for t in texts]
    return fake


async def test_reingesting_unchanged_document_embeds_nothing(embedder: Mock) -> None:
    store = InMemoryVectorStore()
    text = "one two three four"
    first = await ragfold.ingest_document(
        "doc", text, chunker=CHUNKER, embedder=embedder, store=store
    )
    assert first == ragfold.IngestReport(2, 2, 0, 0, "m1")
    assert await store.chunk_hashes("doc") == {
        chunk.id: (chunk.content_hash, "m1") for chunk in CHUNKER.chunk(text, "doc")
    }

    with patch.object(store, "upsert") as upsert, patch.object(store, "delete_chunks") as delete:
        again = await ragfold.ingest_document(
            "doc", text, chunker=CHUNKER, embedder=embedder, store=store
        )
    assert again == ragfold.IngestReport(2, 0, 2, 0, "m1")
    embedder.embed.assert_awaited_once_with(["one two", "three four"], input_type="document")
    upsert.assert_not_awaited()
    delete.assert_not_awaited()


async def test_edit_shorten_and_extend(embedder: Mock) -> None:
    store = InMemoryVectorStore()
    ingest = partial(
        ragfold.ingest_document, "doc", chunker=CHUNKER, embedder=embedder, store=store
    )
    await ingest("one two three four five six")
    embedder.embed.reset_mock()
    assert await ingest("one two new four") == ragfold.IngestReport(2, 1, 1, 1, "m1")
    embedder.embed.assert_awaited_once_with(["new four"], input_type="document")
    hits = await store.search_vector([1.0], top_k=3)
    assert {hit.id: hit.text for hit in hits} == {"doc:0": "one two", "doc:1": "new four"}

    assert await ingest("one two new four five") == ragfold.IngestReport(3, 1, 2, 0, "m1")
    embedder.embed.assert_awaited_with(["five"], input_type="document")


async def test_model_change_and_force_refresh_all_chunks(embedder: Mock) -> None:
    store = InMemoryVectorStore()
    ingest = partial(
        ragfold.ingest_document,
        "doc",
        "one two three",
        chunker=CHUNKER,
        embedder=embedder,
        store=store,
    )
    await ingest()
    embedder.model = "m2"
    assert await ingest() == ragfold.IngestReport(2, 2, 0, 0, "m2")
    assert {model for _, model in (await store.chunk_hashes("doc")).values()} == {"m2"}
    metadata = {"source": "manual"}
    assert await ingest(force=True, metadata=metadata) == ragfold.IngestReport(2, 2, 0, 0, "m2")
    assert embedder.embed.await_count == 3
    metadata.clear()
    hits = await store.search_vector([1.0], top_k=2, filter={"source": "manual"})
    assert len(hits) == 2
    assert all(hit.metadata["strategy"] == "recursive" for hit in hits)


async def test_empty_text_and_delete_are_scoped_to_one_document(embedder: Mock) -> None:
    store = InMemoryVectorStore()
    ingest = partial(ragfold.ingest_document, chunker=CHUNKER, embedder=embedder, store=store)
    for doc in ("a", "b"):
        await ingest(doc, "one two three")
    assert await ingest("a", "") == ragfold.IngestReport(0, 0, 0, 2, "m1")
    assert embedder.embed.await_count == 2
    assert await store.chunk_hashes("a") == {}
    assert set(await store.chunk_hashes("b")) == {"b:0", "b:1"}
    assert await ragfold.delete_document("b", store=store) == 2
    assert await ragfold.delete_document("b", store=store) == 0
    assert await store.chunk_hashes("b") == {}


async def test_failed_embedding_preserves_old_and_trailing_chunks(embedder: Mock) -> None:
    store = InMemoryVectorStore()
    ingest = partial(
        ragfold.ingest_document, "doc", chunker=CHUNKER, embedder=embedder, store=store
    )
    await ingest("one two three four five")
    before = await store.chunk_hashes("doc")
    embedder.embed.side_effect = RuntimeError("unavailable")
    with pytest.raises(RuntimeError, match="unavailable"):
        await ingest("changed")
    assert await store.chunk_hashes("doc") == before


@pytest.mark.parametrize("vectors", [[], [[1.0, 2.0]]])
async def test_bad_vector_count_or_dimension_prevents_write(
    embedder: Mock, vectors: list[list[float]]
) -> None:
    store = InMemoryVectorStore()
    embedder.embed.side_effect = None
    embedder.embed.return_value = vectors
    with pytest.raises(ValueError):
        await ragfold.ingest_document("doc", "one", chunker=CHUNKER, embedder=embedder, store=store)
    assert await store.chunk_hashes("doc") == {}


@pytest.mark.parametrize("ids", [("other",), ("doc", "doc")])
async def test_foreign_or_duplicate_chunk_ids_rejected_before_embedding(
    embedder: Mock, ids: tuple[str, ...]
) -> None:
    chunker = Mock()
    chunker.chunk.return_value = [ragfold.Chunk(doc, "one", 0, content_hash="h") for doc in ids]
    with pytest.raises(ValueError, match="ID"):
        await ragfold.ingest_document(
            "doc", "one", chunker=chunker, embedder=embedder, store=InMemoryVectorStore()
        )
    embedder.embed.assert_not_awaited()


async def test_chunk_locations_reach_the_store(embedder: Mock) -> None:
    store = InMemoryVectorStore()
    chunker = Mock()
    chunker.chunk.return_value = [
        ragfold.Chunk("doc", "one", 0, start=1, end=4, content_hash="h", heading_path=("A",))
    ]
    await ragfold.ingest_document("doc", " one", chunker=chunker, embedder=embedder, store=store)
    (hit,) = await store.search_vector([1.0], top_k=1)
    assert hit.content_hash == "h"
    assert hit.metadata == {"start": 1, "end": 4, "heading_path": ("A",)}
