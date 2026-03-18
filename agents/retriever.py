from __future__ import annotations

import logging

from agents.base import BaseAgent
from agents.prompts import build_retrieval_prompt
from agents.schemas import RetrievalResult
from memory.node import Entity, MemoryNode

logger = logging.getLogger("llm_memory.agents.retriever")


class RetrievalAgent(BaseAgent):
    """Decides which memories to surface for the current turn."""

    def run(
        self, context: list[dict[str, str]], user_message: str
    ) -> str:
        # 1. Get all existing buckets
        all_buckets = self._graph.list_buckets()
        if not all_buckets:
            return ""

        # 2. Ask LLM which buckets are relevant
        conversation_context = "\n".join(
            f"{msg['role']}: {msg['content']}" for msg in context[-6:]
        )
        prompt = build_retrieval_prompt(user_message, conversation_context, all_buckets)
        llm_response = self._llm.complete_structured(
            messages=[{"role": "user", "content": prompt}],
            schema=RetrievalResult,
        )
        chosen_buckets = [choice["bucket"] for choice in llm_response.get("buckets", [])]

        # 3. Fetch nodes from chosen buckets (both entities)
        nodes: list[MemoryNode] = []
        for bucket in chosen_buckets:
            nodes.extend(self._graph.query_bucket(bucket, Entity.PLAYER))
            nodes.extend(self._graph.query_bucket(bucket, Entity.CHARACTER))

        # 4. Follow links one hop from each node
        for node in list(nodes):
            nodes.extend(self._graph.traverse(node.id, max_hops=1))

        # 5. Deduplicate, sort by confidence, truncate
        seen: set[str] = set()
        unique: list[MemoryNode] = []
        for node in nodes:
            if node.id not in seen:
                seen.add(node.id)
                unique.append(node)
        unique.sort(key=lambda n: n.confidence, reverse=True)
        unique = unique[: self._config.max_nodes_injected]

        # 6. Format as a text block to inject into the roleplay prompt
        if not unique:
            return ""
        lines = [f"[{n.entity.value}] ({n.bucket}) {n.content}" for n in unique]
        return "\n".join(lines)
