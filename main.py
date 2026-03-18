from __future__ import annotations

import os
import sys
import logging

from dotenv import load_dotenv

from config import Config
from logging_config import setup_logging
from memory.store import MemoryStore
from memory.graph import MemoryGraph
from session import RoleplaySession

logger = logging.getLogger("llm_memory.main")


def _build_provider(config: Config):
    """Pick a provider based on which API key is set."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        from llm.anthropic import AnthropicProvider
        return AnthropicProvider(config)
    if os.environ.get("OPENAI_API_KEY"):
        from llm.openai import OpenAIProvider
        return OpenAIProvider(config)
    print("Error: Set ANTHROPIC_API_KEY or OPENAI_API_KEY environment variable.")
    sys.exit(1)


def main() -> None:
    load_dotenv()
    setup_logging()
    config = Config()
    store = MemoryStore(config.db_path)
    graph = MemoryGraph(store=store, config=config)
    llm = _build_provider(config)
    session = RoleplaySession(llm=llm, graph=graph, config=config)

    print("Memory Roleplay System")
    print("Type 'quit' to exit.\n")

    try:
        while True:
            user_input = input("You: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ("quit", "exit"):
                break
            response = session.turn(user_input)
            print(f"\nCharacter: {response}\n")
    except (KeyboardInterrupt, EOFError):
        print("\nGoodbye!")
    finally:
        store.close()


if __name__ == "__main__":
    main()
