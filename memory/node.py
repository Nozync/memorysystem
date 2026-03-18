from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum


class Entity(Enum):
    PLAYER = "player"
    CHARACTER = "character"


@dataclass
class MemoryNode:
    id: str
    content: str
    bucket: str
    entity: Entity
    confidence: float
    created_at: datetime
    updated_at: datetime


@dataclass
class MemoryLink:
    id: str
    source_id: str
    target_id: str
    relation: str
    created_at: datetime
