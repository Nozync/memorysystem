from __future__ import annotations

from config import Config
from llm.base import LLMProvider
from memory.graph import MemoryGraph


class BaseAgent:
    """Abstract base for all agents. Holds shared dependencies."""

    def __init__(
        self, llm: LLMProvider, graph: MemoryGraph, config: Config
    ) -> None:
        self._llm = llm
        self._graph = graph
        self._config = config
