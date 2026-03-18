from __future__ import annotations

import logging
import uuid
from datetime import datetime
from exceptions import NodeNotFoundError
from collections import deque

from config import Config
from memory.node import Entity, MemoryLink, MemoryNode
from memory.store import MemoryStore

logger = logging.getLogger("llm_memory.graph")


class MemoryGraph:
    """High-level graph operations. Delegates persistence to MemoryStore."""

    def __init__(self, store: MemoryStore, config: Config) -> None:
        self._store = store
        self._config = config

    def add_node(
        self,
        content: str,
        bucket: str,
        entity: Entity,
        confidence: float = 1.0,
    ) -> MemoryNode:
        node = MemoryNode(
            id = str(uuid.uuid4()),
            content = content,
            bucket = bucket,
            entity = entity,
            confidence = confidence,
            created_at = datetime.now(),
            updated_at = datetime.now(),
        )
        self._store.insert_node(node)
        return node

    def add_link(
        self, source_id: str, target_id: str, relation: str
    ) -> MemoryLink:
        link = MemoryLink(
            id = str(uuid.uuid4()),
            source_id = source_id,
            target_id = target_id,
            relation = relation,
            created_at = datetime.now(),
        )
        self._store.insert_link(link)
        return link

    def get_node(self, node_id: str) -> MemoryNode:
        node = self._store.get_node(node_id)
        if node is None:
            raise NodeNotFoundError(f"Node {node_id} does not exist")
        return node

    def query_bucket(
        self, bucket: str, entity: Entity
    ) -> list[MemoryNode]:
        return self._store.query_nodes_by_bucket(bucket, entity)

    def traverse(
        self, node_id: str, max_hops: int | None = None
    ) -> list[MemoryNode]:
        q = deque()
        hops = max_hops if max_hops is not None else self._config.max_hops
        visited: set[str] = {node_id}
        result: list[MemoryNode] = []

        links = self._store.get_links_from(node_id)
        for link in links:
            q.append((link.target_id, 1))

        while q:
            current_id, depth = q.popleft()
            if current_id in visited:
                continue
            visited.add(current_id)
            result.append(self.get_node(current_id))
            if depth < hops:
                for link in self._store.get_links_from(current_id):
                    if link.target_id not in visited:
                        q.append((link.target_id, depth + 1))

        return result

    def list_buckets(self, entity: Entity | None = None) -> dict[str, int]:
        return self._store.list_buckets(entity)

    def update_node(self, node_id: str, **kwargs: str | float) -> None:
        return self._store.update_node(node_id, updated_at = datetime.now().isoformat(), **kwargs)
