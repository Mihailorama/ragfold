import asyncio
from collections.abc import Sequence
from unittest.mock import AsyncMock

import pytest

from ragfold import CallableEmbedder, Embedder


@pytest.mark.asyncio
async def test_callable_embedder_batches_and_preserves_order() -> None:
    calls: list[tuple[int, str]] = []

    async def encode(texts: Sequence[str], input_type: str) -> list[list[float]]:
        calls.append((len(texts), input_type))
        return [[float(text)] for text in texts]

    embedder: Embedder = CallableEmbedder(encode, model="test", dimension=1)
    assert isinstance(embedder, Embedder)
    assert (embedder.model, embedder.dimension) == ("test", 1)
    texts = [str(i) for i in range(130)]
    assert await embedder.embed(texts, input_type="document") == [[float(i)] for i in range(130)]
    assert calls == [(64, "document"), (64, "document"), (2, "document")]


@pytest.mark.asyncio
async def test_concurrent_calls_share_limit_and_preserve_order() -> None:
    active = peak = 0
    finished: list[str] = []

    async def encode(texts: Sequence[str], input_type: str) -> list[list[float]]:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0)
        if texts[0] == "1":
            await asyncio.sleep(0)
        finished.append(texts[0])
        active -= 1
        return [[float(texts[0])]]

    embedder = CallableEmbedder(encode, model="test", dimension=1, batch_size=1, max_concurrency=2)
    vectors, other = await asyncio.gather(
        embedder.embed(["1", "2", "3"], input_type="query"),
        embedder.embed(["4"], input_type="document"),
    )
    assert peak == 2
    assert finished.index("2") < finished.index("1")
    assert vectors == [[1.0], [2.0], [3.0]]
    assert other == [[4.0]]


@pytest.mark.asyncio
async def test_invalid_batch_stops_sequential_calls() -> None:
    encode = AsyncMock(side_effect=[[[1.0]], [], [[2.0], [3.0]]])
    embedder = CallableEmbedder(encode, model="test", dimension=1, batch_size=1)
    with pytest.raises(ValueError, match="count"):
        await embedder.embed(["1", "2", "3"], input_type="document")
    assert encode.await_count == 2


@pytest.mark.asyncio
async def test_empty_input_skips_callable_but_empty_string_passes_through() -> None:
    encode = AsyncMock(return_value=[[1.0]])
    embedder = CallableEmbedder(encode, model="test", dimension=1)
    assert await embedder.embed([], input_type="query") == []
    encode.assert_not_called()
    assert await embedder.embed([""], input_type="query") == [[1.0]]
    encode.assert_awaited_once_with([""], "query")


@pytest.mark.parametrize("dimension,batch_size,concurrency", [(0, 1, 1), (1, -1, 1), (1, 1, 0)])
def test_nonpositive_sizes_are_rejected(dimension: int, batch_size: int, concurrency: int) -> None:
    with pytest.raises(ValueError):
        CallableEmbedder(
            AsyncMock(),
            model="test",
            dimension=dimension,
            batch_size=batch_size,
            max_concurrency=concurrency,
        )
