# LLM Roleplay Memory System

A dynamic knowledge-graph memory system for LLM-powered roleplay. Stores long-term memories about both the human player and the AI character, organized into self-created categories with cross-linked associations between related memories.

## How It Works

Every conversation turn runs a three-stage pipeline:

1. **Retrieval** — an LLM agent reasons about which memory categories are relevant to the current message and fetches them
2. **Roleplay** — the AI character responds with injected memory context
3. **Extraction** — an LLM agent reads the exchange, identifies new facts, and writes them to the memory graph with cross-links to related nodes

Memories are stored as a directed graph: nodes are atomic facts, edges are labeled relations (e.g. `motivates`, `contradicts`, `elaborates`). Categories (buckets) are invented on the fly by the extraction agent — no fixed taxonomy.

## Setup

### Requirements

- Python 3.11+
- An Anthropic or OpenAI API key

### Install

```bash
pip install anthropic openai python-dotenv
```

### Configure

Copy `.env.example` to `.env` and fill in your API key:

```bash
cp .env.example .env
```

Set **one** of:

```
ANTHROPIC_API_KEY=your-key-here
OPENAI_API_KEY=your-key-here
```

The provider is selected automatically based on which key is present. If both are set, Anthropic is used.

## Usage

```bash
python main.py
```

Type messages as the player. The character responds with full memory context. Type `quit` or `exit` to stop. The memory database (`memory.db`) persists across sessions.

## Project Structure

```
├── main.py              # Entry point / REPL
├── session.py           # RoleplaySession — per-turn orchestrator
├── config.py            # All tuneable settings (model, db path, limits)
├── agents/
│   ├── extractor.py     # Reads exchange, writes new memory nodes + links
│   ├── retriever.py     # Decides which memories to surface each turn
│   └── prompts.py       # LLM prompt templates
├── memory/
│   ├── graph.py         # Core graph operations (add, link, query)
│   ├── node.py          # MemoryNode and MemoryLink dataclasses
│   └── store.py         # SQLite persistence layer
├── llm/
│   ├── base.py          # Abstract LLMProvider interface
│   ├── anthropic.py     # Claude implementation
│   └── openai.py        # OpenAI implementation
└── tests/               # pytest test suite
```

## Configuration

All settings live in `config.py`:

| Setting | Default | Description |
|---|---|---|
| `db_path` | `memory.db` | SQLite database file |
| `model` | `claude-sonnet-4-6` | LLM model to use |
| `max_hops` | `2` | Link traversal depth during retrieval |
| `max_nodes_injected` | `20` | Max memory nodes injected per turn |
| `extraction_confidence_threshold` | `0.5` | Min confidence to store a new memory |

## Running Tests

```bash
pytest
```
