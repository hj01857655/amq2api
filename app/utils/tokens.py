"""
Token counting utilities.

Consolidates the repeated pattern of counting tokens using tiktoken
with a fallback to character-based estimation.
"""
import logging

logger = logging.getLogger(__name__)


def count_tokens(text: str) -> int:
    """Count tokens in text using tiktoken, with character-based fallback.

    Uses the cl100k_base encoding (same family as Claude/GPT-4).
    Falls back to len(text) // 4 if tiktoken is unavailable.
    """
    if not text:
        return 0

    try:
        import tiktoken
        encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))
    except Exception as e:
        logger.debug(f"tiktoken 计数失败,使用简化估算: {e}")
        return max(1, len(text) // 4)
