from __future__ import annotations


class MemorySystemError(Exception):
    """Base exception for the memory system."""


class StoreError(MemorySystemError):
    """Raised when a persistence operation fails."""


class NodeNotFoundError(MemorySystemError):
    """Raised when a referenced node ID does not exist."""


class ProviderError(MemorySystemError):
    """Raised when an LLM provider call fails."""


class ExtractionError(MemorySystemError):
    """Raised when the extraction agent cannot parse LLM output."""


class ValidationError(MemorySystemError):
    """Raised when structured LLM output fails schema validation."""
