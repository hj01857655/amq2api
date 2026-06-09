"""
OpenAI compatibility utilities.

Consolidates the repeated stop-reason mapping and chunk construction
used in the OpenAI stream/non-stream converters.
"""
import uuid
from typing import Optional


# Mapping from Claude stop_reason to OpenAI finish_reason
STOP_REASON_MAP = {
    "end_turn": "stop",
    "max_tokens": "length",
    "stop_sequence": "stop",
    "tool_use": "tool_calls",
}


def map_stop_reason(claude_stop_reason: str) -> str:
    """Map a Claude stop_reason to an OpenAI finish_reason."""
    return STOP_REASON_MAP.get(claude_stop_reason, "stop")


def build_openai_chunk(
    created: int,
    model: str,
    delta: dict,
    finish_reason: Optional[str] = None,
    index: int = 0,
) -> dict:
    """Build an OpenAI chat.completion.chunk object.

    Args:
        created: Unix timestamp.
        model: Model name for the response.
        delta: The delta dict (content, role, tool_calls, etc.).
        finish_reason: Optional finish reason string.
        index: Choice index (default 0).

    Returns:
        A dict matching the OpenAI chat.completion.chunk schema.
    """
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": index,
            "delta": delta,
            "finish_reason": finish_reason,
        }],
    }
