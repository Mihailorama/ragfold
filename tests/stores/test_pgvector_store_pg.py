"""Use a disposable pgvector database with permission to create a test role."""

import os
from collections.abc import AsyncIterator
from dataclasses import replace
from typing import Any
from uuid import uuid4

import pytest

from ragfold.stores import PgVectorStore, PgVectorTable, StoredChunk, create_statements

pytestmark = [
    pytest.mark.slow,
    pytest.mark.postgres,
    pytest.mark.skipif(not os.getenv("RAGFOLD_TEST_PG_DSN"), reason="RAGFOLD_TEST_PG_DSN unset"),
]


@pytest.fixture
async def conn() -> AsyncIterator[Any]:
    import asyncpg

    connection = await asyncpg.connect(os.environ["RAGFOLD_TEST_PG_DSN"])
    try:
        await connection.execute("BEGIN")
        await connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
        yield connection
    finally:
        try:
            await connection.execute("ROLLBACK")
        finally:
            await connection.close()


async def test_round_trip(conn: Any) -> None:
    table = PgVectorTable(f"chunks_{uuid4().hex}", 2, text="body", text_search_config="english")
    for sql in create_statements(table):
        await conn.execute(sql)
    store = PgVectorStore(conn, table, filter_columns=("metadata.source",))
    chunk = StoredChunk("a", "doc", 0, "old", [0.0, 1.0], "h1", "m1", {"source": "web"})
    await store.upsert([chunk, replace(chunk, id="b", chunk_index=1)])
    await store.upsert(
        [replace(chunk, text="running", vector=[1.0, 0.0], content_hash="h2", embedding_model="m2")]
    )
    assert await store.chunk_hashes("doc") == {"a": ("h2", "m2"), "b": ("h1", "m1")}
    hits = await store.search_vector([1.0, 0.0], top_k=10, filter={"metadata.source": "web"})
    assert [(h.id, h.score) for h in hits] == [("a", 1.0), ("b", 0.0)]
    assert hits[0].text == "running" and hits[0].metadata == chunk.metadata
    assert [h.id for h in await store.search_text("run", top_k=2)] == ["a"]
    assert await store.delete_chunks(["a"]) == 1
    assert await store.delete_documents(["doc"]) == 1
    assert await store.chunk_hashes("doc") == {}


async def test_rls_iterative_search_in_callers_transaction(conn: Any) -> None:
    table = PgVectorTable(f"chunks_{uuid4().hex}", 2)
    org_column = "org_id text NOT NULL DEFAULT current_setting('app.org_id', true)"
    for sql in create_statements(table, extra_columns=[org_column]):
        await conn.execute(sql)
    role = f"reader_{uuid4().hex}"
    await conn.execute(f"CREATE ROLE {role} NOLOGIN")
    await conn.execute(f"GRANT {role} TO CURRENT_USER")
    await conn.execute(f"GRANT SELECT ON {table.name} TO {role}")
    await conn.execute(f"ALTER TABLE {table.name} ENABLE ROW LEVEL SECURITY")
    await conn.execute(
        f"CREATE POLICY tenant ON {table.name} USING (org_id = current_setting('app.org_id', true))"
    )
    store = PgVectorStore(conn, table, iterative_scan="strict_order", ef_search=8)
    for org, count, offset in (("b", 200, 0), ("a", 10, 200)):
        await conn.execute("SELECT set_config('app.org_id', $1, true)", org)
        await store.upsert(
            [
                StoredChunk(f"{org}{i}", org, i, "shared", [1.0, (i + offset) / 210], "h", "m")
                for i in range(count)
            ]
        )
    await conn.execute(f"ANALYZE {table.name}")
    await conn.execute("SET LOCAL enable_seqscan = off")
    await conn.execute(f"SET LOCAL ROLE {role}")
    assert await store.chunk_hashes("b") == {}
    # A sequential scan would fill the limit even without iterative scans.
    await conn.execute("SET LOCAL hnsw.iterative_scan = off")
    baseline = PgVectorStore(conn, table, ef_search=8)
    assert len(await baseline.search_vector([1.0, 0.0], top_k=5)) < 5
    hits = await store.search_vector([1.0, 0.0], top_k=5)
    assert len(hits) == 5
    assert {hit.document_id for hit in hits} == {"a"}
    assert len(await store.search_text("shared", top_k=20)) == 10
