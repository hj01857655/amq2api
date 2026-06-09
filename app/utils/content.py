"""
Message content extraction utilities.

Consolidates the repeated pattern of extracting text from Claude-style
message content (string, list of blocks with type=text/tool_result, etc.)
used across converter.py, stream_handler_new.py, and openai_converter.py.
"""
from typing import Any, List, Dict, Optional


def extract_text_from_content(content: Any) -> str:
    """Extract plain text from Claude-style message content.

    Handles:
    - str: returned as-is
    - list of dicts: extracts text from blocks with type="text"
    - other: returns str(content)
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts: List[str] = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    text_parts.append(block.get("text", ""))
                elif "text" in block and block.get("type") not in ("tool_use", "tool_result", "image"):
                    text_parts.append(block["text"])
        return "\n".join(text_parts)
    return str(content) if content else ""


def extract_system_text(system: Optional[Any]) -> str:
    """Extract system prompt text from Claude request system field.

    Handles both the simple string form and the list-of-blocks form.
    """
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        text_parts: List[str] = []
        for block in system:
            if isinstance(block, dict) and block.get("type") == "text":
                text_parts.append(block.get("text", ""))
        return "\n".join(text_parts)
    return ""


def extract_all_text_for_token_estimation(request_data: dict) -> str:
    """Extract all text content from a Claude request for token estimation.

    Collects text from system prompt, all messages (including tool_use inputs
    and tool_result contents), and tool definitions.
    """
    import json

    text_parts: List[str] = []

    # System prompt
    system = request_data.get("system", "")
    if system:
        text_parts.append(extract_system_text(system))

    # Messages
    messages = request_data.get("messages", [])
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            text_parts.append(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    if block.get("type") == "text":
                        text_parts.append(block.get("text", ""))
                    elif block.get("type") == "tool_use":
                        text_parts.append(block.get("name", ""))
                        text_parts.append(json.dumps(block.get("input", {})))
                    elif block.get("type") == "tool_result":
                        tool_result_content = block.get("content", [])
                        if isinstance(tool_result_content, str):
                            text_parts.append(tool_result_content)
                        elif isinstance(tool_result_content, list):
                            for result_block in tool_result_content:
                                if isinstance(result_block, dict) and result_block.get("type") == "text":
                                    text_parts.append(result_block.get("text", ""))
                                elif isinstance(result_block, str):
                                    text_parts.append(result_block)

    # Tool definitions
    tools = request_data.get("tools", [])
    for tool in tools:
        text_parts.append(tool.get("name", ""))
        text_parts.append(tool.get("description", ""))
        text_parts.append(json.dumps(tool.get("input_schema", {})))

    return "\n".join(text_parts)
