"""
SSE (Server-Sent Events) parsing utilities.

Consolidates the repeated pattern of parsing SSE event text into
structured event_type + data pairs, used in both the OpenAI adapter
and the non-streaming response collector in app_new.py.
"""
import json
import logging
from typing import Generator, Optional, Tuple

logger = logging.getLogger(__name__)


def parse_sse_events(text: str) -> Generator[Tuple[Optional[str], dict], None, None]:
    """Parse SSE-formatted text into (event_type, data_dict) pairs.

    Yields tuples of (event_type, parsed_json_data) for each valid
    data line in the SSE text. Skips empty lines, comments, and
    unparseable data.

    Args:
        text: Raw SSE text (may contain multiple events separated by newlines).

    Yields:
        (event_type, data_dict): event_type may be None if no "event:" line preceded the data.
    """
    event_type: Optional[str] = None

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue

        if line.startswith("event: "):
            event_type = line[7:].strip()
            continue

        if not line.startswith("data: "):
            continue

        data_str = line[6:].strip()
        if data_str == "[DONE]":
            continue

        try:
            data = json.loads(data_str)
        except json.JSONDecodeError:
            logger.warning(f"无法解析 SSE 数据为 JSON: {data_str[:200]}")
            continue

        yield (event_type, data)
        event_type = None
