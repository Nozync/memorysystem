from __future__ import annotations

from agents.extractor import ExtractionAgent
from memory.node import Entity


class TestExtractionAgent:
    """Integration tests for ExtractionAgent with mock LLMProvider."""

    def test_adds_extracted_nodes_to_graph(self, mock_llm, graph, config):
        mock_llm.structured_response = {
            "nodes": [
                {"content": "has blue eyes", "bucket": "appearance", "entity": "player", "confidence": 0.9},
            ],
            "links": [],
        }
        agent = ExtractionAgent(mock_llm, graph, config)
        agent.run("User: I have blue eyes\nAssistant: Noted!")

        nodes = graph.query_bucket("appearance", Entity.PLAYER)
        assert len(nodes) == 1
        assert nodes[0].content == "has blue eyes"
        assert nodes[0].confidence == 0.9

    def test_adds_multiple_nodes(self, mock_llm, graph, config):
        mock_llm.structured_response = {
            "nodes": [
                {"content": "has blue eyes", "bucket": "appearance", "entity": "player", "confidence": 0.9},
                {"content": "is brave", "bucket": "personality", "entity": "character", "confidence": 0.8},
            ],
            "links": [],
        }
        agent = ExtractionAgent(mock_llm, graph, config)
        agent.run("User: hello\nAssistant: hi")

        assert len(graph.query_bucket("appearance", Entity.PLAYER)) == 1
        assert len(graph.query_bucket("personality", Entity.CHARACTER)) == 1

    def test_skips_low_confidence_nodes(self, mock_llm, graph, config):
        config.extraction_confidence_threshold = 0.5
        mock_llm.structured_response = {
            "nodes": [
                {"content": "maybe tall", "bucket": "appearance", "entity": "player", "confidence": 0.3},
                {"content": "definitely kind", "bucket": "personality", "entity": "player", "confidence": 0.8},
            ],
            "links": [],
        }
        agent = ExtractionAgent(mock_llm, graph, config)
        agent.run("User: hello\nAssistant: hi")

        assert len(graph.query_bucket("appearance", Entity.PLAYER)) == 0
        assert len(graph.query_bucket("personality", Entity.PLAYER)) == 1

    def test_creates_links_between_nodes(self, mock_llm, graph, config):
        graph.add_node("rebellious", "personality", Entity.PLAYER)
        mock_llm.structured_response = {
            "nodes": [
                {"content": "has red hair", "bucket": "appearance", "entity": "player", "confidence": 0.9},
            ],
            "links": [
                {"source_content": "has red hair", "target_content": "rebellious", "relation": "motivated_by"},
            ],
        }
        agent = ExtractionAgent(mock_llm, graph, config)
        agent.run("User: I dyed my hair red\nAssistant: bold choice")

        nodes = graph.query_bucket("appearance", Entity.PLAYER)
        assert len(nodes) == 1
        linked = graph.traverse(nodes[0].id, max_hops=1)
        assert len(linked) == 1
        assert linked[0].content == "rebellious"

    def test_skips_link_with_missing_source(self, mock_llm, graph, config):
        mock_llm.structured_response = {
            "nodes": [],
            "links": [
                {"source_content": "nonexistent", "target_content": "also nonexistent", "relation": "relates"},
            ],
        }
        agent = ExtractionAgent(mock_llm, graph, config)
        agent.run("User: hello\nAssistant: hi")
        # should not raise — just logs a warning

    def test_handles_empty_response(self, mock_llm, graph, config):
        mock_llm.structured_response = {"nodes": [], "links": []}
        agent = ExtractionAgent(mock_llm, graph, config)
        agent.run("User: hello\nAssistant: hi")

        assert graph.list_buckets() == {}

    def test_passes_existing_buckets_to_llm(self, mock_llm, graph, config):
        graph.add_node("existing fact", "appearance", Entity.PLAYER)
        mock_llm.structured_response = {"nodes": [], "links": []}

        agent = ExtractionAgent(mock_llm, graph, config)
        agent.run("User: hello\nAssistant: hi")

        assert len(mock_llm.structured_calls) == 1
        prompt = mock_llm.structured_calls[0][0][0]["content"]
        assert "appearance" in prompt
