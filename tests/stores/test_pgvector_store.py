import asyncio
import json
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import pytest

from ragfold.stores import (
    AsyncConnection,
    PgVectorStore,
    PgVectorTable,
    ScoredChunk,
    StoredChunk,
    TextSearchStore,
    VectorStore,
)

TABLE = PgVectorTable("kb.chunks", 2)
CHUNK = StoredChunk("c1", "d1", 0, "private text", [0.1, 0.2], "h1", "m1", {"source": "web"})


class Connection:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, tuple[Any, ...]]] = []
        self.rows: list[dict[str, Any]] = []
        self.busy = False

    async def execute(self, query: str, *args: Any) -> str:
        self.calls.append(("execute", query, args))
        return "DELETE 12"

    async def executemany(self, query: str, args: Sequence[Sequence[Any]]) -> None:
        self.calls.append(("executemany", query, tuple(args)))

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        assert not self.busy, "concurrent operations on one connection"
        self.busy = True
        self.calls.append(("fetch", query, args))
        await asyncio.sleep(0)
        self.busy = False
        return self.rows


async def test_store_never_manages_transactions_or_ddl() -> None:
    conn = Connection()
    assert isinstance(conn, AsyncConnection)
    store = PgVectorStore(conn, TABLE)
    assert isinstance(store, VectorStore)
    assert isinstance(store, TextSearchStore)
    await store.upsert([CHUNK])
    await store.chunk_hashes("d1")
    await store.search_vector(CHUNK.vector, top_k=5)
    await store.search_text(CHUNK.text, top_k=5)
    await store.delete_documents(["d1"])
    await store.delete_chunks(["c1"])
    assert [sql.split()[0].upper() for _, sql, _ in conn.calls] == [
        "INSERT",
        "SELECT",
        "SELECT",
        "SELECT",
        "DELETE",
        "DELETE",
    ]
    for _, sql, args in conn.calls:
        assert ";" not in sql and "set_config" not in sql.lower()
        assert "$1" in sql and args
        assert CHUNK.text not in sql


async def test_upsert_binds_one_batch_in_schema_order() -> None:
    conn = Connection()
    table = replace(TABLE, id="key_id", text="body", embedding="vec", metadata="attrs")
    store = PgVectorStore(conn, table)
    await store.upsert([CHUNK, replace(CHUNK, id="c2", chunk_index=1)])
    [(method, sql, rows)] = conn.calls
    assert method == "executemany"
    assert "INSERT INTO kb.chunks (key_id, document_id, chunk_index, body, vec," in sql
    assert "VALUES ($1, $2, $3, $4, $5::text::vector, $6, $7, $8" in sql
    assert "ON CONFLICT (key_id) DO UPDATE" in sql
    for name in (
        "document_id",
        "chunk_index",
        "body",
        "vec",
        "content_hash",
        "embedding_model",
        "attrs",
    ):
        assert f"{name} = EXCLUDED.{name}" in sql
    assert len(rows) == 2
    assert rows[0][:-1] == ("c1", "d1", 0, CHUNK.text, "[0.1,0.2]", "h1", "m1")
    assert json.loads(rows[0][-1]) == CHUNK.metadata
    assert rows[1][:3] == ("c2", "d1", 1)


async def test_hashes_and_delete_counts_use_configured_columns() -> None:
    conn = Connection()
    table = replace(
        TABLE, id="key_id", document_id="doc", content_hash="digest", embedding_model="model"
    )
    store = PgVectorStore(conn, table)
    conn.rows = [{"id": "c1", "content_hash": "h1", "embedding_model": "m1"}]
    assert await store.chunk_hashes("d1") == {"c1": ("h1", "m1")}
    assert await store.delete_documents(["d1"]) == 12
    assert await store.delete_chunks(["c1", "c2"]) == 12
    assert conn.calls == [
        (
            "fetch",
            "SELECT key_id AS id, digest AS content_hash, model AS embedding_model "
            "FROM kb.chunks WHERE doc = $1",
            ("d1",),
        ),
        ("execute", "DELETE FROM kb.chunks WHERE doc = ANY($1)", (["d1"],)),
        ("execute", "DELETE FROM kb.chunks WHERE key_id = ANY($1)", (["c1", "c2"],)),
    ]


async def test_search_binds_filters_and_scores_on_one_connection() -> None:
    conn = Connection()
    table = replace(
        TABLE,
        text="body",
        embedding="vec",
        metadata="attrs",
        tsv="terms",
        text_search_config="english",
    )
    store = PgVectorStore(conn, table, filter_columns=("org_id", "metadata.source"))
    hit = ScoredChunk("c1", "d1", 0, CHUNK.text, "h1", "m1", CHUNK.metadata, score=0.75)
    conn.rows = [dict(vars(hit), metadata=json.dumps(CHUNK.metadata))]
    del conn.rows[0]["scores"]
    scope = {"org_id": "tenant", "metadata.source": "customer's site"}
    vector, text = await asyncio.gather(
        store.search_vector((0.1, 0.2), top_k=7, filter=scope),
        store.search_text(CHUNK.text, top_k=3, filter=scope),
    )
    assert vector == [replace(hit, scores={"vector": 0.75})]
    assert text == [replace(hit, scores={"text": 0.75})]
    (_, sql, args), (_, fts, text_args) = conn.calls
    assert "1 - (vec <=> $1::text::vector) AS score" in sql
    assert "ORDER BY vec <=> $1::text::vector LIMIT $5" in sql
    assert args == ("[0.1,0.2]", "tenant", "source", "customer's site", 7)
    assert "terms @@ websearch_to_tsquery($2::text::regconfig, $1)" in fts
    assert "ts_rank_cd(terms," in fts and "ORDER BY score DESC LIMIT $6" in fts
    assert text_args == (CHUNK.text, "english", "tenant", "source", "customer's site", 3)
    for statement, n in ((sql, 2), (fts, 3)):
        assert "body AS text" in statement
        assert f"org_id = ${n}" in statement
        assert f"attrs ->> ${n + 1}::text = ${n + 2}" in statement
        assert all(value not in statement for value in (CHUNK.text, *scope.values(), "source"))


async def test_metadata_null_requires_a_present_key() -> None:
    conn = Connection()
    store = PgVectorStore(conn, TABLE, filter_columns=("metadata.source", "org_id"))
    await store.search_vector(
        CHUNK.vector, top_k=1, filter={"metadata.source": None, "org_id": None}
    )
    [(_, sql, args)] = conn.calls
    assert "metadata -> $2::text = $3::text::jsonb AND org_id IS NULL" in sql
    assert args == ("[0.1,0.2]", "source", "null", 1)


async def test_settings_are_local_and_vector_only() -> None:
    conn = Connection()
    store = PgVectorStore(conn, TABLE, iterative_scan="relaxed_order", ef_search=80)
    await store.search_vector(CHUNK.vector, top_k=1)
    await store.search_text("word", top_k=1)
    assert conn.calls[:2] == [
        ("execute", "SET LOCAL hnsw.iterative_scan = relaxed_order", ()),
        ("execute", "SET LOCAL hnsw.ef_search = 80", ()),
    ]
    assert [method for method, _, _ in conn.calls[2:]] == ["fetch", "fetch"]
    assert conn.calls[2][1].endswith("ORDER BY embedding <=> $1::text::vector LIMIT $2")


@pytest.mark.parametrize(
    "options",
    [
        {"iterative_scan": "strict_order; COMMIT"},
        {"ef_search": "1; COMMIT"},
        {"ef_search": True},
        {"ef_search": 0},
        {"filter_columns": ("org_id; COMMIT",)},
    ],
)
def test_invalid_sql_options_fail_before_io(options: dict[str, Any]) -> None:
    conn = Connection()
    with pytest.raises(ValueError):
        PgVectorStore(conn, TABLE, **options)
    assert conn.calls == []


async def test_empty_operations_and_unknown_filters_issue_no_sql() -> None:
    conn = Connection()
    store = PgVectorStore(conn, TABLE, iterative_scan="strict_order", filter_columns=("source",))
    await store.upsert([])
    assert await store.delete_documents([]) == await store.delete_chunks([]) == 0
    assert await store.search_text("word", top_k=-1) == []
    assert await store.search_vector(CHUNK.vector, top_k=0) == []
    with pytest.raises(ValueError, match="filter"):
        await store.search_vector(CHUNK.vector, top_k=1, filter={"metadata.source": "web"})
    with pytest.raises(ValueError, match="filter"):
        await store.search_text("word", top_k=1, filter={"unknown": "web"})
    assert conn.calls == []
