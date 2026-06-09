"""
Usage logging utilities.

Consolidates the duplicated pattern of recording usage logs and
updating account statistics after a request completes.
"""
import logging
from datetime import datetime
from typing import Optional

from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)


def record_usage(
    db: Session,
    account,
    account_pool_manager,
    model: str,
    endpoint: str,
    input_tokens: int,
    output_tokens: int,
    response_time: float,
    api_key_info: Optional[dict] = None,
    ip_address: Optional[str] = None,
    user_agent: Optional[str] = None,
) -> None:
    """Record a usage log entry and update account statistics.

    Args:
        db: SQLAlchemy session.
        account: The Account ORM object used for this request.
        account_pool_manager: The pool manager instance (to call record_success).
        model: Model name used in the request.
        endpoint: API endpoint path (e.g. "/v1/messages").
        input_tokens: Number of input tokens.
        output_tokens: Number of output tokens.
        response_time: Time taken for the request in seconds.
        api_key_info: Optional dict with "api_key_id" key.
        ip_address: Client IP address.
        user_agent: Client User-Agent header.
    """
    try:
        from app.models.database import UsageLog

        usage_log = UsageLog(
            api_key_id=api_key_info.get("api_key_id") if api_key_info else None,
            account_id=account.id,
            model=model,
            endpoint=endpoint,
            method="POST",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            status_code=200,
            response_time=response_time,
            ip_address=ip_address,
            user_agent=user_agent,
        )
        db.add(usage_log)

        account_pool_manager.record_success(db, account.id)
        account.total_requests += 1
        account.total_tokens += (input_tokens + output_tokens)
        account.last_used = datetime.now()

        db.commit()
    except Exception as e:
        logger.error(f"记录使用日志失败: {e}", exc_info=True)
        db.rollback()
