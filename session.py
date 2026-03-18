from __future__ import annotations

import logging

from agents.extractor import ExtractionAgent
from agents.prompts import build_roleplay_prompt
from agents.retriever import RetrievalAgent
from config import Config
from llm.base import LLMProvider
from memory.graph import MemoryGraph

logger = logging.getLogger("llm_memory.session")


class RoleplaySession:
    """Main orchestrator. One instance per conversation."""

    def __init__(
        self, llm: LLMProvider, graph: MemoryGraph, config: Config
    ) -> None:
        self._llm = llm
        self._graph = graph
        self._config = config
        self._history: list[dict[str, str]] = []
        self._retriever = RetrievalAgent(llm, graph, config)
        self._extractor = ExtractionAgent(llm, graph, config)

    def turn(self, user_message: str) -> str:
        # 1. Retrieve relevant memories
        memories = self._retriever.run(self._history, user_message)
        logger.info("Retrieved %d chars of memory context", len(memories))

        # 2. Build roleplay prompt with memories injected
        messages = build_roleplay_prompt(memories, self._history, user_message)

        # 3. Get roleplay response
        response = self._llm.complete(messages)

        # 4. Update conversation history
        self._history.append({"role": "user", "content": user_message})
        self._history.append({"role": "assistant", "content": response})

        # 5. Extract new memories from this exchange
        exchange = f"User: {user_message}\nAssistant: {response}"
        self._extractor.run(exchange)

        return response
