"""Async text embeddings supplied by the caller."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from typing import Literal, Protocol, runtime_checkable

_InputType = Literal["query", "document"]


@runtime_checkable
class Embedder(Protocol):
    model: str
    dimension: int

    async def embed(self, texts: Sequence[str], *, input_type: _InputType) -> list[list[float]]: ...


class CallableEmbedder:
    """Batch calls to an async fn(texts, input_type) and return vectors in input order."""

    def __init__(
        self,
        fn: Callable[[Sequence[str], _InputType], Awaitable[list[list[float]]]],
        *,
        model: str,
        dimension: int,
        batch_size: int = 64,
        max_concurrency: int = 1,
    ) -> None:
        if dimension < 1 or batch_size < 1 or max_concurrency < 1:
            raise ValueError("dimension, batch_size and max_concurrency must be positive")
        self.model = model
        self.dimension = dimension
        self._fn = fn
        self._batch_size = batch_size
        self._max_concurrency = max_concurrency
        self._semaphore = asyncio.Semaphore(max_concurrency)

    async def embed(self, texts: Sequence[str], *, input_type: _InputType) -> list[list[float]]:
        starts = range(0, len(texts), self._batch_size)
        pending = iter(starts)
        result: list[list[float]] = [[]] * len(texts)

        async def worker() -> None:
            for start in pending:
                batch = texts[start : start + self._batch_size]
                async with self._semaphore:
                    vectors = await self._fn(batch, input_type)
                if len(vectors) != len(batch):
                    raise ValueError(
                        f"Vector count mismatch: expected {len(batch)}, got {len(vectors)}"
                    )
                for vector in vectors:
                    if len(vector) != self.dimension:
                        raise ValueError(
                            f"Vector dimension: expected {self.dimension}, got {len(vector)}"
                        )
                result[start : start + len(batch)] = vectors

        # Bound worker creation per call and share the semaphore across calls.
        count = min(self._max_concurrency, len(starts))
        workers = [asyncio.create_task(worker()) for _ in range(count)]
        try:
            await asyncio.gather(*workers)
        except BaseException:
            for task in workers:
                task.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            raise
        return result
