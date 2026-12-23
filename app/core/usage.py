"""Persist chat turns (analytics) and per-user monthly usage (dashboard)."""
import logging
import uuid
from datetime import datetime, timezone

from sqlalchemy import func
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.core.db.database import AsyncSessionLocal
from app.core.db.models import ChatLog, MonthlyUsage
from app.core.email.sender import send_usage_alert_email
from app.core.quota import add_usage_alert

logger = logging.getLogger(__name__)


async def record_chat_turn(
    *,
    session_id: str | None,
    namespace_id: str,
    question: str,
    answer: str,
    detected_language: str | None,
    retrieval_score: float | None,
    tokens_used: int,
    translation_used: bool = False,
    user_id: str | None = None,
) -> None:
    """Uses its own DB session because it runs after the streaming response has finished."""
    alert = None
    try:
        async with AsyncSessionLocal() as db:
            if session_id:
                sid = session_id[:36]
                lang = (detected_language or "")[:10] or None
                db.add(ChatLog(
                    id=str(uuid.uuid4()), session_id=sid, namespace_id=namespace_id,
                    role="user", content=question, detected_language=lang,
                ))
                db.add(ChatLog(
                    id=str(uuid.uuid4()), session_id=sid, namespace_id=namespace_id,
                    role="assistant", content=answer, detected_language=lang,
                    retrieval_score=retrieval_score, tokens_used=tokens_used,
                    translation_used=translation_used,
                ))

            if user_id:
                year_month = datetime.now(timezone.utc).strftime("%Y-%m")
                stmt = pg_insert(MonthlyUsage).values(
                    id=str(uuid.uuid4()), user_id=user_id, year_month=year_month,
                    total_tokens=tokens_used, total_queries=1,
                )
                stmt = stmt.on_conflict_do_update(
                    index_elements=["user_id", "year_month"],
                    set_={
                        "total_tokens": MonthlyUsage.total_tokens + tokens_used,
                        "total_queries": MonthlyUsage.total_queries + 1,
                        "updated_at": func.now(),
                    },
                )
                total = (await db.execute(stmt.returning(MonthlyUsage.total_tokens))).scalar_one()
                alert = await add_usage_alert(db, user_id, total - tokens_used, total)

            await db.commit()
        if alert:
            await send_usage_alert_email(*alert)
    except Exception:
        logger.exception("Failed to record chat usage")