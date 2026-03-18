from __future__ import annotations

from session import RoleplaySession
from memory.node import Entity


class TestRoleplaySession:
    """E2E test: full single-turn pipeline with stub LLM."""

    def test_single_turn_returns_response(self, mock_llm, graph, config):
        mock_llm.complete_response = "Hello adventurer!"
        mock_llm.structured_response = {"nodes": [], "links": []}

        session = RoleplaySession(mock_llm, graph, config)
        response = session.turn("Hi there")

        assert response == "Hello adventurer!"

    def test_turn_stores_history(self, mock_llm, graph, config):
        mock_llm.complete_response = "Greetings!"
        mock_llm.structured_response = {"nodes": [], "links": []}

        session = RoleplaySession(mock_llm, graph, config)
        session.turn("Hello")

        assert len(session._history) == 2
        assert session._history[0] == {"role": "user", "content": "Hello"}
        assert session._history[1] == {"role": "assistant", "content": "Greetings!"}

    def test_turn_calls_extractor(self, mock_llm, graph, config):
        mock_llm.complete_response = "I see you have blue eyes."
        mock_llm.structured_response = {
            "nodes": [
                {"content": "has blue eyes", "bucket": "appearance", "entity": "player", "confidence": 0.9},
            ],
            "links": [],
        }

        session = RoleplaySession(mock_llm, graph, config)
        session.turn("I have blue eyes")

        nodes = graph.query_bucket("appearance", Entity.PLAYER)
        assert len(nodes) == 1
        assert nodes[0].content == "has blue eyes"

    def test_multi_turn_builds_history(self, mock_llm, graph, config):
        mock_llm.complete_response = "Response 1"
        mock_llm.structured_response = {"nodes": [], "links": []}

        session = RoleplaySession(mock_llm, graph, config)
        session.turn("Message 1")

        mock_llm.complete_response = "Response 2"
        session.turn("Message 2")

        assert len(session._history) == 4

    def test_retriever_uses_stored_memories(self, mock_llm, graph, config):
        graph.add_node("player is a warrior", "class", Entity.PLAYER)

        mock_llm.complete_response = "Ah, a fellow warrior!"
        mock_llm.structured_response = {
            "buckets": [{"bucket": "class", "reason": "relevant"}],
            "nodes": [],
            "links": [],
        }

        session = RoleplaySession(mock_llm, graph, config)
        session.turn("What do you know about me?")

        roleplay_call = mock_llm.complete_calls[0]
        system_msg = roleplay_call[0]["content"]
        assert "warrior" in system_msg
