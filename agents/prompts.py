from __future__ import annotations


def build_extraction_prompt(
    exchange: str, existing_buckets: dict[str, int]
) -> str:
    """Build the prompt sent to the LLM for memory extraction."""
    if existing_buckets:
        bucket_lines = "\n".join(
            f"  - {name} ({count} nodes)" for name, count in existing_buckets.items()
        )
        bucket_section = f"Existing buckets (reuse these when possible):\n{bucket_lines}"
    else:
        bucket_section = "No buckets exist yet. Create new ones as needed."

    return (
        "You are a memory extraction agent for a roleplay system.\n"
        "Read the following exchange and extract any new facts worth remembering "
        "about the player (human) or the character (AI).\n\n"
        "For each fact, provide:\n"
        "- content: the atomic fact as a short sentence\n"
        "- bucket: a category name (reuse existing buckets when the fact fits)\n"
        "- entity: \"player\" or \"character\"\n"
        "- confidence: 0.0 to 1.0 (how certain is this fact?)\n\n"
        "You may also provide links between nodes if they are related "
        "(e.g., a motivation explains an appearance choice). "
        "For each link, set source_content to the content of the source node "
        "and target_content to the exact content string of the target node "
        "(either one you just extracted, or an existing one you know precisely).\n\n"
        f"{bucket_section}\n\n"
        f"Exchange:\n{exchange}\n\n"
        "Extract only genuinely new or updated facts. Do not repeat known information."
    )


def build_retrieval_prompt(
    user_message: str,
    conversation_context: str,
    available_buckets: dict[str, int],
) -> str:
    """Build the prompt sent to the LLM to choose which buckets to retrieve."""
    bucket_lines = "\n".join(
        f"  - {name} ({count} nodes)" for name, count in available_buckets.items()
    )
    return (
        "You are a memory retrieval agent for a roleplay system.\n"
        "Given the current conversation and available memory buckets, "
        "choose which buckets contain memories relevant to the current moment.\n\n"
        f"Recent conversation:\n{conversation_context}\n\n"
        f"Latest user message:\n{user_message}\n\n"
        f"Available buckets:\n{bucket_lines}\n\n"
        "Pick only the buckets that are relevant. For each, explain briefly why."
    )


def build_roleplay_prompt(
    memories: str, history: list[dict[str, str]], user_message: str
) -> list[dict[str, str]]:
    """Build the full message list for the roleplay response, with memories injected."""
    system_content = "You are a roleplay character. Stay in character at all times."
    if memories:
        system_content += (
            "\n\nHere are relevant memories about the player and yourself. "
            "Use them naturally — don't list them, just let them inform your response:\n"
            f"{memories}"
        )

    messages: list[dict[str, str]] = [{"role": "system", "content": system_content}]
    messages.extend(history)
    messages.append({"role": "user", "content": user_message})
    return messages
