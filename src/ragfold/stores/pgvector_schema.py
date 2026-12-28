"""Describe a pgvector table and render SQL without connecting to a database."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

_IDENTIFIER = r"[A-Za-z_][A-Za-z0-9_]*"
_TABLE_NAME = rf"(?:{_IDENTIFIER}\.)?{_IDENTIFIER}"


@dataclass(frozen=True)
class PgVectorTable:
    """Unquoted SQL names for a cosine vector table, optionally qualified by schema."""

    name: str
    dimension: int
    id: str = "id"
    document_id: str = "document_id"
    chunk_index: str = "chunk_index"
    text: str = "text"
    embedding: str = "embedding"
    tsv: str = "tsv"
    content_hash: str = "content_hash"
    embedding_model: str = "embedding_model"
    metadata: str = "metadata"
    text_search_config: str = "simple"
    distance: Literal["cosine"] = "cosine"

    def __post_init__(self) -> None:
        if type(self.dimension) is not int or not 1 <= self.dimension <= 2000:
            raise ValueError(
                "HNSW vector dimension must be an integer from 1 to 2000 "
                "(see ROADMAP.md for halfvec support)"
            )
        if self.distance != "cosine":
            raise ValueError("Only cosine distance is supported")
        for field, value in vars(self).items():
            if field in ("dimension", "distance"):
                continue
            pattern = _TABLE_NAME if field == "name" else _IDENTIFIER
            if not isinstance(value, str) or not re.fullmatch(pattern, value):
                raise ValueError(f"Invalid SQL identifier for {field}")


def create_statements(
    table: PgVectorTable, *, extra_columns: Sequence[str] = (), create_extension: bool = False
) -> list[str]:
    """Return migration SQL. Only pass trusted, raw SQL definitions in extra_columns."""
    columns = [
        f"{table.id} text PRIMARY KEY",
        f"{table.document_id} text NOT NULL",
        f"{table.chunk_index} integer NOT NULL",
        f"{table.text} text NOT NULL",
        f"{table.embedding} vector({table.dimension}) NOT NULL",
        f"{table.tsv} tsvector GENERATED ALWAYS AS "
        f"(to_tsvector('{table.text_search_config}'::regconfig, {table.text})) STORED",
        f"{table.content_hash} text NOT NULL",
        f"{table.embedding_model} text NOT NULL",
        f"{table.metadata} jsonb NOT NULL DEFAULT '{{}}'::jsonb",
        *extra_columns,
        f"UNIQUE ({table.document_id}, {table.chunk_index})",
    ]
    definitions = ",\n    ".join(columns)
    base = table.name.rsplit(".", 1)[-1]
    statements = [
        f"CREATE TABLE IF NOT EXISTS {table.name} (\n    {definitions}\n)",
        f"CREATE INDEX IF NOT EXISTS {base}_hnsw_idx ON {table.name} "
        f"USING hnsw ({table.embedding} vector_cosine_ops)",
        f"CREATE INDEX IF NOT EXISTS {base}_gin_idx ON {table.name} USING gin ({table.tsv})",
        f"CREATE INDEX IF NOT EXISTS {base}_btree_idx ON {table.name} "
        f"USING btree ({table.document_id})",
    ]
    if create_extension:
        statements.insert(0, "CREATE EXTENSION IF NOT EXISTS vector")
    return statements


def drop_statements(table: PgVectorTable) -> list[str]:
    """Return SQL to drop the table and its indexes, leaving the extension installed."""
    return [f"DROP TABLE IF EXISTS {table.name}"]
