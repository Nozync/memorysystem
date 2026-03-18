from __future__ import annotations

from typing import Protocol


class LLMProvider(Protocol):
    """Model-agnostic interface. All agents depend on this, never on concrete SDKs."""

    def complete(self, messages: list[dict[str, str]]) -> str: ...

    def complete_structured(
        self, messages: list[dict[str, str]], schema: type
    ) -> dict: ...
