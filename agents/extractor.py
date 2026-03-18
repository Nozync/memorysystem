from __future__ import annotations

import logging

from agents.base import BaseAgent
from agents.prompts import build_extraction_prompt
from agents.schemas import ExtractionResult
from memory.node import Entity

logger = logging.getLogger("llm_memory.agents.extractor")


class ExtractionAgent(BaseAgent):
    """Reads a completed exchange and writes new memories + links to the graph."""

    def run(self, exchange: str) -> None:
        # 1. Get existing buckets so the LLM can reuse them
        existing_buckets = self._graph.list_buckets()

        # 2. Ask the LLM to extract new facts
        prompt = build_extraction_prompt(exchange, existing_buckets)
        llm_response = self._llm.complete_structured(
            messages=[{"role": "user", "content": prompt}],
            schema=ExtractionResult,
        )

        # 3. Add each extracted node to the graph
        node_map: dict[str, str] = {}  # content -> node id (for linking)
        for extracted in llm_response.get("nodes", []):
            confidence = extracted.get("confidence", 1.0)
            if confidence < self._config.extraction_confidence_threshold:
                logger.debug("Skipping low-confidence node: %s", extracted["content"])
                continue
            node = self._graph.add_node(
                content=extracted["content"],
                bucket=extracted["bucket"],
                entity=Entity(extracted["entity"]),
                confidence=confidence,
            )
            node_map[extracted["content"]] = node.id

        # 4. Add each extracted link
        for extracted_link in llm_response.get("links", []):
            source_id = node_map.get(extracted_link["source_content"])
            if source_id is None:
                logger.warning("Link source not found: %s", extracted_link["source_content"])
                continue
            target_content = extracted_link["target_content"]
            # Resolve target: check newly created nodes first, then existing DB nodes
            target_id = node_map.get(target_content)
            if target_id is None:
                existing = self._graph._store.find_node_by_content(target_content)
                if existing is None:
                    logger.warning("Link target not found, skipping: %s", target_content)
                    continue
                target_id = existing.id
            self._graph.add_link(
                source_id=source_id,
                target_id=target_id,
                relation=extracted_link["relation"],
            )
