"""Incremental document ingestion into a caller-supplied store."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ragfold.embeddings import Embedder
from ragfold.preprocessing import Chunker
from ragfold.stores import StoredChunk, VectorStore


@dataclass(frozen=True)
class IngestReport:
    chunks_total: int
    embedded: int
    unchanged: int
    deleted: int
    embedding_model: str


async def ingest_document(
    document_id: str,
    text: str,
    *,
    chunker: Chunker,
    embedder: Embedder,
    store: VectorStore,
    metadata: Mapping[str, Any] | None = None,
    force: bool = False,
) -> IngestReport:
    """Replace a document, reusing chunks with the same ID, content hash and model.

    Use force=True to refresh metadata on unchanged chunks. The caller owns
    the transaction and serializes writes to the same document.
    """
    chunks = chunker.chunk(text, document_id=document_id)
    existing = await store.chunk_hashes(document_id)
    model = embedder.model
    hashes: dict[str, str] = {}
    changed = []
    for chunk in chunks:
        if chunk.document_id != document_id or chunk.id in hashes:
            raise ValueError("Chunk IDs must be unique and belong to the requested document")
        if not chunk.content_hash:
            raise ValueError("Ingestion requires a content hash for every chunk")
        hashes[chunk.id] = chunk.content_hash
        if force or existing.get(chunk.id) != (chunk.content_hash, model):
            changed.append(chunk)

    if changed:
        vectors = await embedder.embed([c.text for c in changed], input_type="document")
        updates = []
        for chunk, vector in zip(changed, vectors, strict=True):
            if len(vector) != embedder.dimension:
                raise ValueError(
                    f"Vector dimension: expected {embedder.dimension}, got {len(vector)}"
                )
            updates.append(
                StoredChunk(
                    id=chunk.id,
                    document_id=document_id,
                    chunk_index=chunk.index,
                    text=chunk.text,
                    vector=vector,
                    content_hash=hashes[chunk.id],
                    embedding_model=model,
                    metadata={
                        "start": chunk.start,
                        "end": chunk.end,
                        "heading_path": chunk.heading_path,
                        **chunk.metadata,
                        **(metadata or {}),
                    },
                )
            )
        await store.upsert(updates)

    removed = [key for key in existing if key not in hashes]
    deleted = await store.delete_chunks(removed) if removed else 0
    return IngestReport(len(chunks), len(changed), len(chunks) - len(changed), deleted, model)


async def delete_document(document_id: str, *, store: VectorStore) -> int:
    """Delete all chunks of one document and return the number removed."""
    return await store.delete_documents([document_id])
