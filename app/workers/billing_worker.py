"""
Billing background worker: starts scheduled plans, expires lapsed ones and sends expiry reminders
(in-app + e-mail) 7, 3 and 1 days before the end.

    python -m app.workers.billing_worker
"""
import asyncio
import logging
import math
from datetime import timedelta

from sqlalchemy import or_, and_, select

from app.config import settings
from app.core import billing
from app.core.db.database import AsyncSessionLocal
from app.core.db.models import User, Subscription, Project
from app.core.entitlements import apply_limits
from app.core.email.sender import send_renewal_reminder_email

from app.core.account import purge_pending

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("billing_worker")


async def apply_due_changes() -> None:
    now = billing.utcnow()
    async with AsyncSessionLocal() as db:
        user_ids = (await db.execute(select(Subscription.user_id).distinct().where(or_(
            and_(Subscription.status == "active", Subscription.expires_at <= now),
            and_(Subscription.status == "scheduled", Subscription.starts_at <= now),
        )))).scalars().all()
    for user_id in user_ids:  # one transaction per user: one failure doesn't block the others
        try:
            async with AsyncSessionLocal() as db:
                await billing.sync_user(db, await billing.lock_user(db, user_id))
                await db.commit()
        except Exception:
            logger.exception(f"Could not update subscription of user {user_id}")


async def remind(subscription_id: str) -> None:
    async with AsyncSessionLocal() as db:
        sub = await db.scalar(select(Subscription).where(Subscription.id == subscription_id).with_for_update())
        now = billing.utcnow()
        if not sub or sub.status != "active" or sub.expires_at <= now:
            return
        user = await db.get(User, sub.user_id)
        if not user or user.suspended_at or user.purge_requested_at or await billing.get_subscription(db, user.id, "scheduled"):
            return  # already renewed or changing plan: nothing to remind about

        days = math.ceil((sub.expires_at - now) / timedelta(days=1))
        due = [d for d in settings.BILLING_REMINDER_DAYS if days <= d]
        if not due:
            return
        stage = min(due)  # after downtime, send only the most urgent reminder
        inapp = (sub.reminders_sent or {}).get("inapp", [])
        emailed = (sub.reminders_sent or {}).get("email", [])
        send_mail = stage not in emailed
        cancelled = sub.cancel_at_period_end
        note = None  # wording for complimentary plans
        if sub.source == "admin":
            paid = await billing.get_paused(db, user.id)
            note = (f"Your paid {paid.plan.title()} plan resumes afterwards." if paid
                    else "Subscribe on the Billing page to keep your features.")

        if stage not in inapp:
            when = "1 day" if days == 1 else f"{days} days"
            action = "Resume it" if cancelled else "Renew"
            billing.notify(db, user.id, f"Your {sub.plan.title()} plan ends in {when}",
                           f"It ends on {sub.expires_at:%d %b %Y}. "
                           + (note or f"{action} on the Billing page to keep your features."),)
        sub.reminders_sent = {"inapp": sorted(set(inapp) | set(due)), "email": sorted(set(emailed) | set(due))}
        await db.commit()  # claim before sending, so the e-mail can't go out twice
        to, name, plan = user.email, user.name, sub.plan

    if not send_mail:
        return
    try:
        await send_renewal_reminder_email(to, name, plan, days, cancelled, note)
        logger.info(f"Sent {days}-day reminder for subscription {subscription_id}")
    except Exception:
        logger.exception("Reminder e-mail failed, will retry on the next run")
        async with AsyncSessionLocal() as db:
            sub = await db.get(Subscription, subscription_id, with_for_update=True)
            sub.reminders_sent = {**sub.reminders_sent, "email": emailed}
            await db.commit()


async def check_renewals() -> None:
    await purge_pending()  # finish any account deletion that failed earlier
    await apply_due_changes()
    now = billing.utcnow()
    horizon = now + timedelta(days=max(settings.BILLING_REMINDER_DAYS, default=0))
    async with AsyncSessionLocal() as db:
        ids = (await db.execute(select(Subscription.id).where(
            Subscription.status == "active", Subscription.expires_at > now, Subscription.expires_at <= horizon,
        ))).scalars().all()
    for subscription_id in ids:
        try:
            await remind(subscription_id)
        except Exception:
            logger.exception(f"Reminder failed for subscription {subscription_id}")

async def reconcile_all() -> None:
    """On start-up, bring existing accounts in line with their plan. Safe to repeat."""
    async with AsyncSessionLocal() as db:
        user_ids = (await db.execute(select(Project.user_id).distinct().where(
            Project.user_id.is_not(None), Project.deleted_at.is_(None)))).scalars().all()
    for user_id in user_ids:
        try:
            async with AsyncSessionLocal() as db:
                await apply_limits(db, await billing.lock_user(db, user_id))
                await db.commit()
        except Exception:
            logger.exception(f"Could not apply plan limits for user {user_id}")


async def run_billing_worker() -> None:
    logger.info("Billing worker started")
    await reconcile_all()
    while True:
        try:
            await check_renewals()
        except Exception:
            logger.exception("Billing worker error")
        await asyncio.sleep(settings.BILLING_CHECK_INTERVAL_SECONDS)


if __name__ == "__main__":
    asyncio.run(run_billing_worker())