from __future__ import annotations

import json
import logging
import typing

import anthropic

from config import Config
from exceptions import ProviderError

logger = logging.getLogger("llm_memory.llm.anthropic")


def _schema_to_json(schema: type) -> dict:
    """Convert a TypedDict class to a JSON-serializable dict for LLM prompts."""
    hints = typing.get_type_hints(schema)
    result = {}
    for field, hint in hints.items():
        origin = typing.get_origin(hint)
        if origin is list:
            args = typing.get_args(hint)
            if args and hasattr(args[0], "__annotations__"):
                result[field] = [_schema_to_json(args[0])]
            else:
                result[field] = [str(args[0]) if args else "any"]
        elif hasattr(hint, "__annotations__"):
            result[field] = _schema_to_json(hint)
        else:
            result[field] = str(hint)
    return result


class AnthropicProvider:
    """Claude implementation of LLMProvider."""

    def __init__(self, config: Config) -> None:
        self._config = config
        self._client = anthropic.Anthropic()

    def complete(self, messages: list[dict[str, str]]) -> str:
        # Anthropic requires system message as a top-level param, not in messages list
        system = ""
        filtered = []
        for msg in messages:
            if msg["role"] == "system":
                system = msg["content"]
            else:
                filtered.append(msg)
        response = self._client.messages.create(
            model=self._config.model,
            system=system,
            messages=filtered,
            max_tokens=1024,
        )
        return response.content[0].text

    def complete_structured(
        self, messages: list[dict[str, str]], schema: type
    ) -> dict:
        schema_json = json.dumps(_schema_to_json(schema), indent=2)
        messages = messages.copy()
        messages.append({
            "role": "user",
            "content": f"Respond ONLY with valid JSON matching this schema:\n{schema_json}",
        })
        raw = self.complete(messages).strip()
        # Strip markdown code fences if present (```json ... ``` or ``` ... ```)
        if raw.startswith("```"):
            raw = raw.split("```", 2)[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip()
        try:
            return json.loads(raw)
        except json.JSONDecodeError as e:
            raise ProviderError(f"Failed to parse structured response: {e}\nRaw: {raw!r}") from e
