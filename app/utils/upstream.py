"""
Upstream request utilities.

Consolidates the repeated pattern of creating byte streams from
upstream HTTP responses and logging request debug info.
"""
import json
import logging
from typing import AsyncIterator

import httpx

logger = logging.getLogger(__name__)


async def create_byte_stream(
    response: httpx.Response,
    on_error=None,
) -> AsyncIterator[bytes]:
    """Create an async byte iterator from an httpx streaming response.

    Args:
        response: The httpx response object (from client.stream context).
        on_error: Optional callback(error) invoked on RequestError.

    Yields:
        Non-empty byte chunks from the upstream response.
    """
    try:
        async for chunk in response.aiter_bytes():
            if chunk:
                yield chunk
    except httpx.RequestError as e:
        logger.error(f"流式请求错误: {e}")
        if on_error:
            on_error(e)


def log_request_debug_info(final_request: dict, prefix: str = "") -> None:
    """Log key structural fields of an upstream request for debugging.

    Args:
        final_request: The CodeWhisperer request dict.
        prefix: Optional prefix to distinguish stream vs non-stream logs.
    """
    conv_state = final_request.get("conversationState", {})
    current_msg = conv_state.get("currentMessage", {}).get("userInputMessage", {})
    context = current_msg.get("userInputMessageContext", {})

    logger.info(
        f"请求结构检查{prefix}: "
        f"conversationId={conv_state.get('conversationId')}, "
        f"history_count={len(conv_state.get('history', []))}, "
        f"has_userInputMessageContext={bool(context)}, "
        f"has_envState={bool(context.get('envState'))}, "
        f"modelId={current_msg.get('modelId')}"
    )

    try:
        request_json = json.dumps(final_request, ensure_ascii=False, indent=2)
        logger.info(f"完整请求体{prefix}（前2000字符）:\n{request_json[:2000]}...")
    except Exception as e:
        logger.warning(f"无法序列化请求体: {e}")
