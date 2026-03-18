from __future__ import annotations

import pytest

from exceptions import NodeNotFoundError
from memory.node import Entity


class TestMemoryGraph:
    """Unit tests for MemoryGraph operations and linking logic."""

    # -- add_node ------------------------------------------------------------

    def test_add_node_returns_node_with_content(self, graph):
        node = graph.add_node("has blue eyes", "appearance", Entity.PLAYER)

        assert node.content == "has blue eyes"
        assert node.bucket == "appearance"
        assert node.entity == Entity.PLAYER
        assert node.confidence == 1.0

    def test_add_node_custom_confidence(self, graph):
        node = graph.add_node("might be tall", "appearance", Entity.PLAYER, confidence=0.6)
        assert node.confidence == 0.6

    def test_add_node_is_retrievable(self, graph):
        node = graph.add_node("has blue eyes", "appearance", Entity.PLAYER)
        fetched = graph.get_node(node.id)
        assert fetched.content == "has blue eyes"

    # -- add_link ------------------------------------------------------------

    def test_add_link_returns_link(self, graph):
        n1 = graph.add_node("has red hair", "appearance", Entity.PLAYER)
        n2 = graph.add_node("rebellious personality", "personality", Entity.PLAYER)
        link = graph.add_link(n1.id, n2.id, "motivated_by")

        assert link.source_id == n1.id
        assert link.target_id == n2.id
        assert link.relation == "motivated_by"

    # -- get_node ------------------------------------------------------------

    def test_get_node_raises_for_missing_id(self, graph):
        with pytest.raises(NodeNotFoundError):
            graph.get_node("nonexistent-id")

    # -- query_bucket --------------------------------------------------------

    def test_query_bucket_returns_matching_nodes(self, graph):
        graph.add_node("blue eyes", "appearance", Entity.PLAYER)
        graph.add_node("tall", "appearance", Entity.PLAYER)
        graph.add_node("kind", "personality", Entity.PLAYER)

        results = graph.query_bucket("appearance", Entity.PLAYER)
        assert len(results) == 2
        contents = {n.content for n in results}
        assert contents == {"blue eyes", "tall"}

    def test_query_bucket_filters_by_entity(self, graph):
        graph.add_node("blue eyes", "appearance", Entity.PLAYER)
        graph.add_node("green eyes", "appearance", Entity.CHARACTER)

        results = graph.query_bucket("appearance", Entity.PLAYER)
        assert len(results) == 1
        assert results[0].content == "blue eyes"

    def test_query_bucket_empty(self, graph):
        assert graph.query_bucket("nonexistent", Entity.PLAYER) == []

    # -- list_buckets --------------------------------------------------------

    def test_list_buckets(self, graph):
        graph.add_node("blue eyes", "appearance", Entity.PLAYER)
        graph.add_node("tall", "appearance", Entity.PLAYER)
        graph.add_node("kind", "personality", Entity.PLAYER)

        buckets = graph.list_buckets()
        assert buckets == {"appearance": 2, "personality": 1}

    def test_list_buckets_filtered(self, graph):
        graph.add_node("blue eyes", "appearance", Entity.PLAYER)
        graph.add_node("green eyes", "appearance", Entity.CHARACTER)

        assert graph.list_buckets(Entity.PLAYER) == {"appearance": 1}
        assert graph.list_buckets(Entity.CHARACTER) == {"appearance": 1}

    # -- update_node ---------------------------------------------------------

    def test_update_node_changes_content(self, graph):
        node = graph.add_node("blue eyes", "appearance", Entity.PLAYER)
        graph.update_node(node.id, content="green eyes")

        fetched = graph.get_node(node.id)
        assert fetched.content == "green eyes"

    def test_update_node_updates_timestamp(self, graph):
        node = graph.add_node("blue eyes", "appearance", Entity.PLAYER)
        original_updated = node.updated_at
        import time
        time.sleep(0.01)
        graph.update_node(node.id, content="green eyes")

        fetched = graph.get_node(node.id)
        assert fetched.updated_at > original_updated

    # -- traverse ------------------------------------------------------------

    def test_traverse_one_hop(self, graph):
        # A -> B -> C, max_hops=1 should only return B
        a = graph.add_node("node A", "test", Entity.PLAYER)
        b = graph.add_node("node B", "test", Entity.PLAYER)
        c = graph.add_node("node C", "test", Entity.PLAYER)
        graph.add_link(a.id, b.id, "relates")
        graph.add_link(b.id, c.id, "relates")

        result = graph.traverse(a.id, max_hops=1)
        ids = {n.id for n in result}
        assert ids == {b.id}

    def test_traverse_two_hops(self, graph):
        # A -> B -> C, max_hops=2 should return B and C
        a = graph.add_node("node A", "test", Entity.PLAYER)
        b = graph.add_node("node B", "test", Entity.PLAYER)
        c = graph.add_node("node C", "test", Entity.PLAYER)
        graph.add_link(a.id, b.id, "relates")
        graph.add_link(b.id, c.id, "relates")

        result = graph.traverse(a.id, max_hops=2)
        ids = {n.id for n in result}
        assert ids == {b.id, c.id}

    def test_traverse_does_not_include_start_node(self, graph):
        a = graph.add_node("node A", "test", Entity.PLAYER)
        b = graph.add_node("node B", "test", Entity.PLAYER)
        graph.add_link(a.id, b.id, "relates")

        result = graph.traverse(a.id, max_hops=1)
        ids = {n.id for n in result}
        assert a.id not in ids

    def test_traverse_handles_cycle(self, graph):
        # A -> B -> A (cycle), should not loop forever
        a = graph.add_node("node A", "test", Entity.PLAYER)
        b = graph.add_node("node B", "test", Entity.PLAYER)
        graph.add_link(a.id, b.id, "relates")
        graph.add_link(b.id, a.id, "relates")

        result = graph.traverse(a.id, max_hops=5)
        ids = {n.id for n in result}
        assert ids == {b.id}

    def test_traverse_no_links(self, graph):
        a = graph.add_node("lonely node", "test", Entity.PLAYER)
        result = graph.traverse(a.id, max_hops=3)
        assert result == []

    def test_traverse_uses_config_max_hops(self, graph):
        # config.max_hops=2, so A -> B -> C -> D should return B, C but not D
        a = graph.add_node("A", "test", Entity.PLAYER)
        b = graph.add_node("B", "test", Entity.PLAYER)
        c = graph.add_node("C", "test", Entity.PLAYER)
        d = graph.add_node("D", "test", Entity.PLAYER)
        graph.add_link(a.id, b.id, "r")
        graph.add_link(b.id, c.id, "r")
        graph.add_link(c.id, d.id, "r")

        result = graph.traverse(a.id)  # no max_hops, uses config default (2)
        ids = {n.id for n in result}
        assert ids == {b.id, c.id}

    def test_traverse_branching(self, graph):
        # A -> B, A -> C (two branches), max_hops=1
        a = graph.add_node("A", "test", Entity.PLAYER)
        b = graph.add_node("B", "test", Entity.PLAYER)
        c = graph.add_node("C", "test", Entity.PLAYER)
        graph.add_link(a.id, b.id, "r")
        graph.add_link(a.id, c.id, "r")

        result = graph.traverse(a.id, max_hops=1)
        ids = {n.id for n in result}
        assert ids == {b.id, c.id}
