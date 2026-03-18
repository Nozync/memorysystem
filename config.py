from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Config:
    """All tuneable values for the memory system. Never hardcode these elsewhere."""

    db_path: str = "memory.db"
    model: str = "claude-sonnet-4-6"
    max_hops: int = 2
    max_nodes_injected: int = 20
    extraction_confidence_threshold: float = 0.5
