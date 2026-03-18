from __future__ import annotations

import pytest

from config import Config
from memory.store import MemoryStore
from memory.graph import MemoryGraph
from memory.node import Entity


class MockLLMProvider:
    """Fake LLM that returns pre-configured responses for testing."""

    def __init__(self) -> None:
        self.complete_response: str = ""
        self.structured_response: dict = {}
        self.complete_calls: list[list[dict[str, str]]] = []
        self.structured_calls: list[tuple[list[dict[str, str]], type]] = []

    def complete(self, messages: list[dict[str, str]]) -> str:
        self.complete_calls.append(messages)
        return self.complete_response

    def complete_structured(
        self, messages: list[dict[str, str]], schema: type
    ) -> dict:
        self.structured_calls.append((messages, schema))
        return self.structured_response


@pytest.fixture
def store():
    s = MemoryStore(":memory:")
    yield s
    s.close()


@pytest.fixture
def config():
    return Config(db_path=":memory:", max_hops=2)


@pytest.fixture
def graph(store, config):
    return MemoryGraph(store=store, config=config)


@pytest.fixture
def mock_llm():
    return MockLLMProvider()
