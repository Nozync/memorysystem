from __future__ import annotations

from typing import TypedDict


class ExtractedNode(TypedDict):
    content: str
    bucket: str
    entity: str  # "player" | "character"
    confidence: float


class ExtractedLink(TypedDict):
    source_content: str
    target_content: str
    relation: str


class ExtractionResult(TypedDict):
    nodes: list[ExtractedNode]
    links: list[ExtractedLink]


class RetrievalBucketChoice(TypedDict):
    bucket: str
    reason: str


class RetrievalResult(TypedDict):
    buckets: list[RetrievalBucketChoice]
