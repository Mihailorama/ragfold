"""Synchronous interfaces retained for existing benchmark adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class VectorRecord:
    id: str
    vector: list[float]
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    score: float = 0.0


class VectorStore(Protocol):
    def is_available(self) -> bool: ...

    def add(self, records: list[VectorRecord]) -> None: ...

    def query(self, vector: list[float], top_k: int = 5) -> list[VectorRecord]: ...
