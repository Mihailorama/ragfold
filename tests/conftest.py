from uuid import uuid4

import pytest


@pytest.fixture
def sentinel() -> str:
    return f"SENTINEL-{uuid4()}"
