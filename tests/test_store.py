from __future__ import annotations

import pytest
from datetime import datetime

from memory.node import Entity, MemoryNode, MemoryLink
from memory.store import MemoryStore


class TestMemoryStore:
    """Unit tests for SQLite persistence (uses in-memory :memory: db)."""

    def _make_node(self, **overrides) -> MemoryNode:
        defaults = dict(
            id="node-1",
            content="has blue eyes",
            bucket="appearance",
            entity=Entity.PLAYER,
            confidence=0.9,
            created_at=datetime(2025, 1, 1),
            updated_at=datetime(2025, 1, 1),
        )
        defaults.update(overrides)
        return MemoryNode(**defaults)

    def _make_link(self, **overrides) -> MemoryLink:
        defaults = dict(
            id="link-1",
            source_id="node-1",
            target_id="node-2",
            relation="motivates",
            created_at=datetime(2025, 1, 1),
        )
        defaults.update(overrides)
        return MemoryLink(**defaults)

    # -- insert & get node ---------------------------------------------------

    def test_insert_and_get_node(self, store):
        node = self._make_node()
        store.insert_node(node)
        result = store.get_node("node-1")

        assert result is not None
        assert result.id == "node-1"
        assert result.content == "has blue eyes"
        assert result.bucket == "appearance"
        assert result.entity == Entity.PLAYER
        assert result.confidence == 0.9

    def test_get_node_returns_none_for_missing_id(self, store):
        assert store.get_node("nonexistent") is None

    # -- query_nodes_by_bucket -----------------------------------------------

    def test_query_nodes_by_bucket(self, store):
        store.insert_node(self._make_node(id="n1", bucket="appearance", entity=Entity.PLAYER))
        store.insert_node(self._make_node(id="n2", bucket="appearance", entity=Entity.PLAYER))
        store.insert_node(self._make_node(id="n3", bucket="personality", entity=Entity.PLAYER))
        store.insert_node(self._make_node(id="n4", bucket="appearance", entity=Entity.CHARACTER))

        results = store.query_nodes_by_bucket("appearance", Entity.PLAYER)
        assert len(results) == 2
        ids = {n.id for n in results}
        assert ids == {"n1", "n2"}

    def test_query_nodes_by_bucket_empty(self, store):
        results = store.query_nodes_by_bucket("nonexistent", Entity.PLAYER)
        assert results == []

    # -- update_node ---------------------------------------------------------

    def test_update_node_content(self, store):
        store.insert_node(self._make_node())
        store.update_node("node-1", content="has green eyes")
        result = store.get_node("node-1")

        assert result is not None
        assert result.content == "has green eyes"

    def test_update_node_multiple_fields(self, store):
        store.insert_node(self._make_node())
        store.update_node("node-1", content="tall", confidence=0.5)
        result = store.get_node("node-1")

        assert result is not None
        assert result.content == "tall"
        assert result.confidence == 0.5

    # -- list_buckets --------------------------------------------------------

    def test_list_buckets_all(self, store):
        store.insert_node(self._make_node(id="n1", bucket="appearance"))
        store.insert_node(self._make_node(id="n2", bucket="appearance"))
        store.insert_node(self._make_node(id="n3", bucket="personality"))

        buckets = store.list_buckets()
        assert buckets == {"appearance": 2, "personality": 1}

    def test_list_buckets_filtered_by_entity(self, store):
        store.insert_node(self._make_node(id="n1", bucket="appearance", entity=Entity.PLAYER))
        store.insert_node(self._make_node(id="n2", bucket="appearance", entity=Entity.CHARACTER))

        buckets = store.list_buckets(Entity.PLAYER)
        assert buckets == {"appearance": 1}

    def test_list_buckets_empty(self, store):
        assert store.list_buckets() == {}

    # -- insert & get links --------------------------------------------------

    def test_insert_and_get_link(self, store):
        store.insert_node(self._make_node(id="node-1"))
        store.insert_node(self._make_node(id="node-2"))
        link = self._make_link()
        store.insert_link(link)

        links = store.get_links_from("node-1")
        assert len(links) == 1
        assert links[0].source_id == "node-1"
        assert links[0].target_id == "node-2"
        assert links[0].relation == "motivates"

    def test_get_links_from_returns_empty_for_no_links(self, store):
        store.insert_node(self._make_node(id="node-1"))
        assert store.get_links_from("node-1") == []

    def test_get_links_from_only_returns_outgoing(self, store):
        store.insert_node(self._make_node(id="node-1"))
        store.insert_node(self._make_node(id="node-2"))
        store.insert_link(self._make_link(id="l1", source_id="node-1", target_id="node-2"))
        store.insert_link(self._make_link(id="l2", source_id="node-2", target_id="node-1"))

        links = store.get_links_from("node-1")
        assert len(links) == 1
        assert links[0].target_id == "node-2"
