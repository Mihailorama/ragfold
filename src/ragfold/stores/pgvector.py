"""Async pgvector storage inside the caller's transaction and RLS scope."""

import asyncio
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal, Protocol, runtime_checkable

from ragfold.fusion import Weights, _resolve_weights
from ragfold.stores.base import ScoredChunk, StoredChunk
from ragfold.stores.pgvector_schema import _IDENTIFIER, PgVectorTable


@runtime_checkable
class AsyncConnection(Protocol):
    """The subset of an asyncpg connection used by PgVectorStore."""

    async def execute(self, query: str, /, *args: Any) -> str: ...

    async def executemany(self, query: str, args: Sequence[Sequence[Any]], /) -> None: ...

    async def fetch(self, query: str, /, *args: Any) -> Sequence[Mapping[str, Any]]: ...


def _vector_text(vector: Sequence[float]) -> str:
    return json.dumps(list(vector), separators=(",", ":"), allow_nan=False)


class PgVectorStore:
    """Search an existing table. HNSW settings last until the caller's transaction ends."""

    def __init__(
        self,
        conn: AsyncConnection,
        table: PgVectorTable,
        *,
        iterative_scan: Literal["off", "relaxed_order", "strict_order"] = "off",
        ef_search: int | None = None,
        filter_columns: Sequence[str] = (),
    ) -> None:
        self._conn = conn
        self._table = table
        self._filter_columns = frozenset(filter_columns)
        for key in self._filter_columns:
            if not re.fullmatch(_IDENTIFIER, key.removeprefix("metadata.")):
                raise ValueError("Invalid filter column")
        # SET LOCAL cannot bind parameters. Only emit validated SQL literals.
        self._settings: list[str] = []
        if iterative_scan == "relaxed_order":
            self._settings.append("SET LOCAL hnsw.iterative_scan = relaxed_order")
        elif iterative_scan == "strict_order":
            self._settings.append("SET LOCAL hnsw.iterative_scan = strict_order")
        elif iterative_scan != "off":
            raise ValueError("Invalid iterative_scan")
        if ef_search is not None:
            if type(ef_search) is not int or ef_search < 1:
                raise ValueError("ef_search must be a positive integer")
            self._settings.append(f"SET LOCAL hnsw.ef_search = {ef_search}")
        # Keep each search and its optional settings together on the shared connection.
        self._search_lock = asyncio.Lock()

    async def upsert(self, chunks: Sequence[StoredChunk]) -> None:
        if not chunks:
            return
        t = self._table
        columns = (
            t.document_id,
            t.chunk_index,
            t.text,
            t.embedding,
            t.content_hash,
            t.embedding_model,
            t.metadata,
        )
        updates = ", ".join(f"{col} = EXCLUDED.{col}" for col in columns)
        await self._conn.executemany(
            f"INSERT INTO {t.name} ({t.id}, {', '.join(columns)}) "
            "VALUES ($1, $2, $3, $4, $5::text::vector, $6, $7, $8::text::jsonb) "
            f"ON CONFLICT ({t.id}) DO UPDATE SET {updates}",
            [
                (
                    c.id,
                    c.document_id,
                    c.chunk_index,
                    c.text,
                    _vector_text(c.vector),
                    c.content_hash,
                    c.embedding_model,
                    json.dumps(c.metadata, allow_nan=False),
                )
                for c in chunks
            ],
        )

    async def _delete(self, column: str, ids: Sequence[str]) -> int:
        if not ids:
            return 0
        # Identifiers come from PgVectorTable, validated against the SQL identifier
        # pattern. Values are bound parameters.
        tag = await self._conn.execute(  # nosemgrep
            f"DELETE FROM {self._table.name} WHERE {column} = ANY($1)", ids
        )
        return int(tag.split()[-1])

    async def delete_documents(self, document_ids: Sequence[str]) -> int:
        return await self._delete(self._table.document_id, document_ids)

    async def delete_chunks(self, chunk_ids: Sequence[str]) -> int:
        return await self._delete(self._table.id, chunk_ids)

    async def chunk_hashes(self, document_id: str) -> dict[str, tuple[str, str]]:
        t = self._table
        rows = await self._conn.fetch(
            f"SELECT {t.id} AS id, {t.content_hash} AS content_hash, "
            f"{t.embedding_model} AS embedding_model FROM {t.name} WHERE {t.document_id} = $1",
            document_id,
        )
        return {r["id"]: (r["content_hash"], r["embedding_model"]) for r in rows}

    async def search_vector(
        self, vector: Sequence[float], *, top_k: int, filter: Mapping[str, Any] | None = None
    ) -> list[ScoredChunk]:
        return await self._search("vector", _vector_text(vector), top_k, filter)

    async def search_text(
        self, query: str, *, top_k: int, filter: Mapping[str, Any] | None = None
    ) -> list[ScoredChunk]:
        return await self._search("text", query, top_k, filter)

    async def search_hybrid(
        self,
        query: str,
        vector: Sequence[float],
        *,
        top_k: int,
        k: int = 60,
        candidates: int = 40,
        weights: Weights | None = (1.0, 1.0),
        filter: Mapping[str, Any] | None = None,
    ) -> list[ScoredChunk]:
        """Fuse up to `candidates` hits per method. Positional weights are vector, then text."""
        if k < 0:
            raise ValueError("k must be nonnegative")
        w = _resolve_weights([("vector", ()), ("text", ())], weights)
        t = self._table
        args = [
            _vector_text(vector),
            query,
            t.text_search_config,
            candidates,
            k,
            w["vector"],
            w["text"],
            top_k,
        ]
        filters = self._filters(filter, args)
        if top_k <= 0 or candidates <= 0:
            return []
        distance = f"{t.embedding} <=> $1::text::vector"
        tsquery = "websearch_to_tsquery($3::text::regconfig, $2)"
        relevance = f"ts_rank_cd({t.tsv}, {tsquery}) DESC"
        sql = f"""WITH vector_hits AS (
            SELECT {t.id} AS id, ROW_NUMBER() OVER (ORDER BY {distance}) AS vector_rank
            FROM {t.name} WHERE TRUE{filters}
            ORDER BY {distance} LIMIT $4
        ), text_hits AS (
            SELECT {t.id} AS id, ROW_NUMBER() OVER (ORDER BY {relevance}) AS text_rank
            FROM {t.name} WHERE {t.tsv} @@ {tsquery}{filters}
            ORDER BY {relevance} LIMIT $4
        )
        SELECT {self._columns()}, r.vector_rank, r.text_rank,
            COALESCE(CAST($6 AS float8) * (CAST(1 AS float8) / ($5 + r.vector_rank)), 0) +
            COALESCE(CAST($7 AS float8) * (CAST(1 AS float8) / ($5 + r.text_rank)), 0) AS score
        FROM (vector_hits FULL OUTER JOIN text_hits USING (id)) AS r
        JOIN {t.name} AS c ON c.{t.id} = r.id
        ORDER BY score DESC, (r.vector_rank IS NOT NULL AND r.text_rank IS NOT NULL) DESC,
                 LEAST(r.vector_rank, r.text_rank), r.id COLLATE "C" LIMIT $8"""
        return await self._fetch("rrf", sql, args)

    def _columns(self) -> str:
        t = self._table
        return (
            f"c.{t.id} AS id, c.{t.document_id} AS document_id, c.{t.chunk_index} AS chunk_index, "
            f"c.{t.text} AS text, c.{t.content_hash} AS content_hash, "
            f"c.{t.embedding_model} AS embedding_model, c.{t.metadata} AS metadata"
        )

    async def _search(
        self, method: str, value: str, top_k: int, filter: Mapping[str, Any] | None
    ) -> list[ScoredChunk]:
        t = self._table
        args: list[Any] = [value]
        if method == "vector":
            order = f"{t.embedding} <=> $1::text::vector"
            score = f"1 - ({order})"
            where = "TRUE"
        else:
            args.append(t.text_search_config)
            query = "websearch_to_tsquery($2::text::regconfig, $1)"
            where = f"{t.tsv} @@ {query}"
            score = f"ts_rank_cd({t.tsv}, {query})"
            order = "score DESC"
        where += self._filters(filter, args)
        if top_k <= 0:
            return []
        args.append(top_k)
        sql = (
            f"SELECT {self._columns()}, {score} AS score "
            f"FROM {t.name} AS c WHERE {where} ORDER BY {order} LIMIT ${len(args)}"
        )
        return await self._fetch(method, sql, args)

    def _filters(self, filter: Mapping[str, Any] | None, args: list[Any]) -> str:
        t = self._table
        where = ""
        for key, expected in (filter or {}).items():
            if key not in self._filter_columns:
                raise ValueError("Unknown filter column")
            if key.startswith("metadata."):
                args.append(key.removeprefix("metadata."))
                if not isinstance(expected, str):
                    # JSON null must not match a missing key.
                    args.append(json.dumps(expected, allow_nan=False))
                    where += (
                        f" AND {t.metadata} -> ${len(args) - 1}::text = ${len(args)}::text::jsonb"
                    )
                    continue
                key = f"{t.metadata} ->> ${len(args)}::text"
            if expected is None:
                where += f" AND {key} IS NULL"
            else:
                args.append(expected)
                where += f" AND {key} = ${len(args)}"
        return where

    async def _fetch(self, method: str, sql: str, args: list[Any]) -> list[ScoredChunk]:
        async with self._search_lock:
            if method != "text":
                for setting in self._settings:
                    await self._conn.execute(setting)
            rows = await self._conn.fetch(sql, *args)
        hits = []
        for row in rows:
            fields = dict(row)
            if isinstance(fields["metadata"], str):
                fields["metadata"] = json.loads(fields["metadata"])
            scores = {method: row["score"]}
            if method == "rrf":
                scores["vector_rank"] = fields.pop("vector_rank") or 0
                scores["text_rank"] = fields.pop("text_rank") or 0
            hits.append(ScoredChunk(**fields, scores=scores))
        return hits
