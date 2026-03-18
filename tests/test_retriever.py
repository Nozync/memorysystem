from __future__ import annotations

from agents.retriever import RetrievalAgent
from memory.node import Entity


class TestRetrievalAgent:
    """Integration tests for RetrievalAgent with mock LLMProvider."""

    def test_returns_empty_when_no_buckets(self, mock_llm, graph, config):
        agent = RetrievalAgent(mock_llm, graph, config)
        result = agent.run([], "hello")
        assert result == ""
        assert len(mock_llm.structured_calls) == 0

    def test_retrieves_nodes_from_chosen_bucket(self, mock_llm, graph, config):
        graph.add_node("has blue eyes", "appearance", Entity.PLAYER)
        graph.add_node("is kind", "personality", Entity.PLAYER)

        mock_llm.structured_response = {
            "buckets": [{"bucket": "appearance", "reason": "relevant"}]
        }
        agent = RetrievalAgent(mock_llm, graph, config)
        result = agent.run([], "describe yourself")

        assert "blue eyes" in result
        assert "kind" not in result

    def test_retrieves_both_entities(self, mock_llm, graph, config):
        graph.add_node("player has scars", "appearance", Entity.PLAYER)
        graph.add_node("character has red eyes", "appearance", Entity.CHARACTER)

        mock_llm.structured_response = {
            "buckets": [{"bucket": "appearance", "reason": "relevant"}]
        }
        agent = RetrievalAgent(mock_llm, graph, config)
        result = agent.run([], "what do we look like?")

        assert "scars" in result
        assert "red eyes" in result

    def test_follows_links_one_hop(self, mock_llm, graph, config):
        n1 = graph.add_node("has red hair", "appearance", Entity.PLAYER)
        n2 = graph.add_node("rebellious", "personality", Entity.PLAYER)
        graph.add_link(n1.id, n2.id, "motivated_by")

        mock_llm.structured_response = {
            "buckets": [{"bucket": "appearance", "reason": "relevant"}]
        }
        agent = RetrievalAgent(mock_llm, graph, config)
        result = agent.run([], "tell me about the player")

        assert "red hair" in result
        assert "rebellious" in result

    def test_deduplicates_nodes(self, mock_llm, graph, config):
        n1 = graph.add_node("has blue eyes", "appearance", Entity.PLAYER)
        n2 = graph.add_node("is tall", "appearance", Entity.PLAYER)
        graph.add_link(n1.id, n2.id, "relates")

        mock_llm.structured_response = {
            "buckets": [{"bucket": "appearance", "reason": "relevant"}]
        }
        agent = RetrievalAgent(mock_llm, graph, config)
        result = agent.run([], "describe")

        assert result.count("blue eyes") == 1
        assert result.count("tall") == 1

    def test_truncates_to_max_nodes(self, mock_llm, graph, config):
        config.max_nodes_injected = 2
        for i in range(5):
            graph.add_node(f"fact {i}", "info", Entity.PLAYER, confidence=0.5 + i * 0.1)

        mock_llm.structured_response = {
            "buckets": [{"bucket": "info", "reason": "relevant"}]
        }
        agent = RetrievalAgent(mock_llm, graph, config)
        result = agent.run([], "tell me")

        lines = result.strip().split("\n")
        assert len(lines) == 2

    def test_sorts_by_confidence(self, mock_llm, graph, config):
        config.max_nodes_injected = 2
        graph.add_node("low confidence fact", "info", Entity.PLAYER, confidence=0.3)
        graph.add_node("high confidence fact", "info", Entity.PLAYER, confidence=0.9)
        graph.add_node("medium confidence fact", "info", Entity.PLAYER, confidence=0.6)

        mock_llm.structured_response = {
            "buckets": [{"bucket": "info", "reason": "relevant"}]
        }
        agent = RetrievalAgent(mock_llm, graph, config)
        result = agent.run([], "tell me")

        lines = result.strip().split("\n")
        assert "high confidence" in lines[0]
        assert "medium confidence" in lines[1]

    def test_handles_empty_llm_response(self, mock_llm, graph, config):
        graph.add_node("something", "info", Entity.PLAYER)
        mock_llm.structured_response = {"buckets": []}

        agent = RetrievalAgent(mock_llm, graph, config)
        result = agent.run([], "hello")
        assert result == ""
