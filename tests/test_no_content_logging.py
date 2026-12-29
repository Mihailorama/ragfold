"""Extend these checks whenever a new stage handles user content."""

import ast
import logging
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

import ragfold
from ragfold import CallableEmbedder, MarkdownChunker, Retriever, StoreEngine
from ragfold.engines import BM25Engine, DocumentChunk, EngineRouter, LightRAGEngine, TextRagEngine
from ragfold.engines._text import rank_passages
from ragfold.fusion import reciprocal_rank_fusion
from ragfold.preprocessing import AdaptiveChunker, RecursiveChunker
from ragfold.stores import (
    InMemoryVectorStore,
    PgVectorStore,
    PgVectorTable,
    StoredChunk,
    create_statements,
)
from ragfold.vectorstores import InMemoryVectorStore as LegacyVectorStore
from ragfold.vectorstores import VectorRecord


@pytest.fixture(autouse=True)
def check_logs(caplog: pytest.LogCaptureFixture, sentinel: str) -> Iterator[None]:
    caplog.set_level(logging.DEBUG)
    yield
    for record in caplog.get_records("call"):
        assert sentinel not in record.getMessage()
        assert sentinel not in repr(vars(record))  # Includes arguments and structured fields.


@pytest.mark.asyncio
async def test_router_and_stores_never_log_or_raise_with_content(sentinel: str) -> None:
    metadata = {"source": sentinel}
    chunk = DocumentChunk("doc", sentinel, metadata)
    router = EngineRouter(
        [TextRagEngine(), BM25Engine()], chunker=AdaptiveChunker(RecursiveChunker())
    )
    single = await router.retrieve([chunk], sentinel)
    hybrid = await router.retrieve_hybrid([chunk], sentinel, engines=["text-rag", "bm25"])
    compared = await router.compare([chunk], [{"query": sentinel, "metadata": metadata}])
    for result in (single, hybrid, compared["text-rag"][0], compared["bm25"][0]):
        assert result.query == result.passages[0].text == sentinel
        assert result.passages[0].metadata["source"] == sentinel

    with pytest.raises(ValueError) as scores:
        rank_passages([chunk], [], top_k=1)
    assert sentinel not in str(scores.value)
    with pytest.raises(ValueError, match="weights") as weights:
        reciprocal_rank_fusion([single.passages], weights=[])
    assert sentinel not in str(weights.value)

    store = LegacyVectorStore()
    store.add([VectorRecord("doc", [1.0], sentinel, metadata)])
    assert store.query([1.0])[0].text == sentinel
    with pytest.raises(ValueError, match="dimension") as add:
        store.add([VectorRecord("other", [1.0, 0.0], sentinel, metadata)])
    assert sentinel not in str(add.value)
    with pytest.raises(ValueError, match="dimension") as query:
        store.query([1.0, 0.0])
    assert sentinel not in str(query.value)


def test_pgvector_schema_never_logs_or_raises_with_content(sentinel: str) -> None:
    table = PgVectorTable("chunks", 3)
    column = f"source text DEFAULT '{sentinel}'"
    assert column in create_statements(table, extra_columns=[column])[0]
    with pytest.raises(ValueError) as error:
        PgVectorTable("chunks", 3, text_search_config=sentinel)
    assert sentinel not in str(error.value)


@pytest.mark.asyncio
async def test_pgvector_store_never_logs_or_copies_content(
    sentinel: str, caplog: pytest.LogCaptureFixture
) -> None:
    conn = AsyncMock()
    table = PgVectorTable("chunks", 1)
    store = PgVectorStore(conn, table, filter_columns=("metadata.source",))
    vector = [12345.625]
    chunk = StoredChunk("a", "doc", 0, sentinel, vector, "hash", sentinel, {"source": sentinel})
    await store.upsert([chunk])
    row = dict(vars(chunk), score=1.0)
    del row["vector"]
    conn.fetch.return_value = [row]
    hits = await store.search_vector(vector, top_k=1, filter={"metadata.source": sentinel})
    assert hits[0].text == sentinel
    assert (await store.search_text(sentinel, top_k=1))[0].metadata == chunk.metadata
    conn.fetch.return_value = [dict(row, vector_rank=1, text_rank=None)]
    hybrid = await store.search_hybrid(
        sentinel, vector, top_k=1, filter={"metadata.source": sentinel}
    )
    assert hybrid[0].text == sentinel and hybrid[0].metadata == chunk.metadata
    with pytest.raises(ValueError) as invalid:
        PgVectorStore(conn, table, filter_columns=(sentinel,))
    with pytest.raises(ValueError) as unknown:
        await store.search_text(sentinel, top_k=1, filter={sentinel: sentinel})
    with pytest.raises(ValueError) as hybrid_filter:
        await store.search_hybrid(sentinel, vector, top_k=1, filter={sentinel: sentinel})
    for error in (invalid, unknown, hybrid_filter):
        assert sentinel not in str(error.value)
    failure = RuntimeError(sentinel)
    conn.fetch.side_effect = failure
    with pytest.raises(RuntimeError) as raised:
        await store.search_vector(vector, top_k=1)
    assert raised.value is failure
    with pytest.raises(RuntimeError) as hybrid_error:
        await store.search_hybrid(sentinel, vector, top_k=1)
    assert hybrid_error.value is failure
    for record in caplog.records:
        assert str(vector[0]) not in repr(vars(record))


@pytest.mark.asyncio
async def test_async_store_never_logs_or_raises_with_content(
    sentinel: str, caplog: pytest.LogCaptureFixture
) -> None:
    store = InMemoryVectorStore()
    vector = [12345.625]
    metadata = {"source": sentinel}
    chunk = StoredChunk("a", "doc", 0, sentinel, vector, "hash", sentinel, metadata)
    await store.upsert([chunk])
    assert await store.chunk_hashes("doc") == {"a": ("hash", sentinel)}
    for hits in (
        await store.search_vector(vector, top_k=1, filter=metadata),
        await store.search_text(sentinel, top_k=1, filter=metadata),
        await store.search_hybrid(sentinel, vector, top_k=1, filter=metadata),
    ):
        assert hits[0].text == hits[0].metadata["source"] == sentinel

    with pytest.raises(ValueError, match="dimension") as upsert:
        await store.upsert([replace(chunk, vector=vector * 2)])
    with pytest.raises(ValueError, match="dimension") as search:
        await store.search_hybrid(sentinel, vector * 2, top_k=1, filter=metadata)
    for error in (upsert, search):
        assert sentinel not in str(error.value)
        assert str(vector[0]) not in str(error.value)
    assert await store.delete_documents(["doc"]) == 1
    for record in caplog.records:
        assert str(vector[0]) not in repr(vars(record))


@pytest.mark.asyncio
async def test_embedder_never_logs_or_copies_content(
    sentinel: str, caplog: pytest.LogCaptureFixture
) -> None:
    vector = [12345.625]
    encode = AsyncMock(return_value=[vector])
    embedder = CallableEmbedder(encode, model=sentinel, dimension=1)
    assert await embedder.embed([sentinel], input_type="query") == [vector]

    for result, message in [([vector], "count.*2.*1"), ([vector, vector * 3], "dimension.*1.*3")]:
        encode.return_value = result
        with pytest.raises(ValueError, match=message) as error:
            await embedder.embed([sentinel, sentinel], input_type="document")
        assert sentinel not in str(error.value)
        assert str(vector[0]) not in str(error.value)

    failure = RuntimeError(sentinel)
    encode.side_effect = failure
    with pytest.raises(RuntimeError) as raised:
        await embedder.embed([sentinel], input_type="query")
    assert raised.value is failure
    for record in caplog.records:
        assert str(vector[0]) not in repr(vars(record))


@pytest.mark.asyncio
async def test_ingestion_never_logs_or_copies_content(
    sentinel: str, caplog: pytest.LogCaptureFixture
) -> None:
    vector = [12345.625]
    store = InMemoryVectorStore()
    encode = AsyncMock(return_value=[vector])
    embedder = CallableEmbedder(encode, model="model", dimension=1)
    report = await ragfold.ingest_document(
        "doc",
        sentinel,
        chunker=RecursiveChunker(),
        embedder=embedder,
        store=store,
        metadata={"source": sentinel},
    )
    assert sentinel not in repr(report)
    assert str(vector[0]) not in repr(report)
    assert await ragfold.delete_document("doc", store=store) == 1

    chunker = Mock()
    chunker.chunk.return_value = [ragfold.Chunk("doc", sentinel, 0)]
    with pytest.raises(ValueError, match="hash") as invalid:
        await ragfold.ingest_document(
            "doc", sentinel, chunker=chunker, embedder=embedder, store=store
        )
    assert sentinel not in str(invalid.value)

    failure = RuntimeError(sentinel)
    encode.side_effect = failure
    with pytest.raises(RuntimeError) as raised:
        await ragfold.ingest_document(
            "doc", sentinel, chunker=RecursiveChunker(), embedder=embedder, store=store
        )
    assert raised.value is failure
    for record in caplog.records:
        assert str(vector[0]) not in repr(vars(record))


@pytest.mark.asyncio
async def test_retriever_never_logs_or_copies_content(
    sentinel: str, caplog: pytest.LogCaptureFixture
) -> None:
    vector = [12345.625]
    metadata = {"source": sentinel}
    store = InMemoryVectorStore()
    await store.upsert([StoredChunk("a", "doc", 0, sentinel, vector, "hash", sentinel, metadata)])
    embedder = CallableEmbedder(AsyncMock(return_value=[vector]), model=sentinel, dimension=1)
    reranker = Mock()
    reranker.rerank = AsyncMock(side_effect=lambda query, passages, **kw: passages)
    retriever = Retriever(store=store, embedder=embedder, reranker=reranker)
    result = await StoreEngine(retriever).retrieve([sentinel], sentinel, filter=metadata)
    assert result.passages[0].text == result.passages[0].metadata["source"] == sentinel

    failure = RuntimeError(sentinel)
    reranker.rerank.side_effect = failure
    with pytest.raises(RuntimeError) as raised:
        await retriever.search(sentinel, filter=metadata)
    assert raised.value is failure

    with pytest.raises(ValueError, match="mode") as invalid:
        Retriever(store=store, mode=sentinel)  # type: ignore[arg-type]
    assert sentinel not in str(invalid.value)

    wrong = CallableEmbedder(AsyncMock(return_value=[vector * 2]), model=sentinel, dimension=2)
    with pytest.raises(ValueError, match="dimension") as error:
        await Retriever(store=store, embedder=wrong).search(sentinel, filter=metadata)
    assert sentinel not in str(error.value)
    assert str(vector[0]) not in str(error.value)
    for record in caplog.records:
        assert str(vector[0]) not in repr(vars(record))


@pytest.mark.asyncio
async def test_invalid_client_result_never_echoes_content(sentinel: str) -> None:
    client = Mock()
    client.retrieve.return_value = {"answer": sentinel, "confidence": sentinel}
    with pytest.raises(ValueError) as error:
        await LightRAGEngine(client).retrieve([sentinel], sentinel)
    assert sentinel not in str(error.value)


@pytest.mark.asyncio
async def test_batch_does_not_copy_client_exception_text(sentinel: str) -> None:
    client = Mock()
    failure = ValueError(sentinel)
    client.retrieve.side_effect = failure
    router = EngineRouter([LightRAGEngine(client)])
    with pytest.raises(ValueError) as error:
        await router.retrieve([sentinel], sentinel)
    assert error.value is failure

    batch = await router.process_batch([sentinel], [sentinel])
    assert batch.failed == 1
    assert sentinel not in batch.errors["q1"]


def test_markdown_chunker_never_logs_or_raises_with_content(sentinel: str) -> None:
    chunker = MarkdownChunker()
    if not chunker.is_available():
        pytest.skip("requires ragfold[chunking]")
    text = f"# {sentinel}\n\n{sentinel}"
    assert sentinel in chunker.chunk(text)[0].text

    def fail(value: str) -> int:
        raise ValueError(sentinel)

    with pytest.raises(ValueError) as error:
        MarkdownChunker(length_function=fail).chunk(text)
    assert sentinel not in str(error.value)
    assert error.value.__suppress_context__


def test_no_print_outside_cli() -> None:
    package = Path(__file__).resolve().parents[1] / "src" / "ragfold"
    for path in package.rglob("*.py"):
        if path == package / "cli.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "print", f"{path}:{node.lineno}"
