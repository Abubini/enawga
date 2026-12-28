"""Monthly token quota (calendar month, UTC)."""
from datetime import datetime, timezone

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import PLAN_LIMITS
from app.core.db.database import AsyncSessionLocal
from app.core.db.models import MonthlyUsage, Notification, User

ALERT_PERCENTS = (100, 80)


async def ensure_quota(user_id: str | None) -> None:
    """Call BEFORE spending tokens. The message is neutral because a bot's visitors can see it."""
    if not user_id:
        return
    async with AsyncSessionLocal() as db:
        user = await db.get(User, user_id)
        if not user:
            return
        if user.suspended_at or user.purge_requested_at:
            raise HTTPException(403, "This assistant is unavailable.")
        used = await db.scalar(select(MonthlyUsage.total_tokens).where(
            MonthlyUsage.user_id == user_id,
            MonthlyUsage.year_month == datetime.now(timezone.utc).strftime("%Y-%m"),
        )) or 0
        if used >= PLAN_LIMITS[user.plan]["monthly_tokens"]:
            raise HTTPException(429, "This assistant has reached its monthly limit. Please try again later.")


async def add_usage_alert(db: AsyncSession, user_id: str, before: int, after: int):
    """Notify once when usage crosses 80% / 100%. Returns (email, name, title, text) to e-mail, or None."""
    user = await db.get(User, user_id)
    if not user:
        return None
    limit = PLAN_LIMITS[user.plan]["monthly_tokens"]
    if limit == float("inf"):
        return None
    for percent in ALERT_PERCENTS:
        if before < limit * percent / 100 <= after:
            if percent == 100:
                title = "Monthly token limit reached"
                text = "Your assistants have stopped answering. Upgrade, or wait until the 1st of next month."
            else:
                title = "You've used 80% of your monthly tokens"
                text = "Your assistants stop answering when the limit is reached."
            db.add(Notification(user_id=user_id, type="billing", title=title, body=text,
                                notification_metadata={"percent": percent}))
            return user.email, user.name, title, text
    return None