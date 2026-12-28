from dataclasses import FrozenInstanceError, replace
from typing import Any

import pytest

from ragfold.stores import PgVectorTable, create_statements, drop_statements


def test_create_statements_golden_sql() -> None:
    table = PgVectorTable("chunks", 1536)
    assert table.distance == "cosine"
    assert create_statements(table) == [
        """CREATE TABLE IF NOT EXISTS chunks (
    id text PRIMARY KEY,
    document_id text NOT NULL,
    chunk_index integer NOT NULL,
    text text NOT NULL,
    embedding vector(1536) NOT NULL,
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('simple'::regconfig, text)) STORED,
    content_hash text NOT NULL,
    embedding_model text NOT NULL,
    metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
    UNIQUE (document_id, chunk_index)
)""",
        "CREATE INDEX IF NOT EXISTS chunks_hnsw_idx ON chunks "
        "USING hnsw (embedding vector_cosine_ops)",
        "CREATE INDEX IF NOT EXISTS chunks_gin_idx ON chunks USING gin (tsv)",
        "CREATE INDEX IF NOT EXISTS chunks_btree_idx ON chunks USING btree (document_id)",
    ]


def test_custom_schema_and_application_columns() -> None:
    table = PgVectorTable(
        "kb.passages",
        2000,
        id="key_id",
        document_id="doc",
        chunk_index="pos",
        text="body",
        embedding="vec",
        tsv="terms",
        content_hash="digest",
        embedding_model="model",
        metadata="attrs",
        text_search_config="english",
    )
    statements = create_statements(
        table,
        extra_columns=["org_id text NOT NULL", "source text DEFAULT 'web'"],
        create_extension=True,
    )
    assert statements == [
        "CREATE EXTENSION IF NOT EXISTS vector",
        """CREATE TABLE IF NOT EXISTS kb.passages (
    key_id text PRIMARY KEY,
    doc text NOT NULL,
    pos integer NOT NULL,
    body text NOT NULL,
    vec vector(2000) NOT NULL,
    terms tsvector GENERATED ALWAYS AS (to_tsvector('english'::regconfig, body)) STORED,
    digest text NOT NULL,
    model text NOT NULL,
    attrs jsonb NOT NULL DEFAULT '{}'::jsonb,
    org_id text NOT NULL,
    source text DEFAULT 'web',
    UNIQUE (doc, pos)
)""",
        "CREATE INDEX IF NOT EXISTS passages_hnsw_idx ON kb.passages "
        "USING hnsw (vec vector_cosine_ops)",
        "CREATE INDEX IF NOT EXISTS passages_gin_idx ON kb.passages USING gin (terms)",
        "CREATE INDEX IF NOT EXISTS passages_btree_idx ON kb.passages USING btree (doc)",
    ]
    assert drop_statements(table) == ["DROP TABLE IF EXISTS kb.passages"]


def test_table_is_frozen() -> None:
    table = PgVectorTable("chunks", 1)
    with pytest.raises(FrozenInstanceError):
        table.name = "other"  # type: ignore[misc]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("name", "chunks; drop"),
        ("name", "a.b.c"),
        ("name", ".chunks"),
        ("name", "9schema.chunks"),
        ("name", "chunks\n"),
        ("embedding", "schema.column"),
        ("text_search_config", "simple'::regconfig) --"),
        ("distance", "l2"),
        ("dimension", 0),
        ("dimension", -1),
        ("dimension", True),
        ("dimension", 1.5),
        ("dimension", "1); DROP TABLE chunks; --"),
    ],
)
def test_invalid_table_options(field: str, value: Any) -> None:
    with pytest.raises(ValueError):
        replace(PgVectorTable("chunks", 1), **{field: value})


def test_dimension_above_hnsw_limit_points_to_halfvec() -> None:
    with pytest.raises(ValueError, match="halfvec"):
        PgVectorTable("chunks", 2001)
