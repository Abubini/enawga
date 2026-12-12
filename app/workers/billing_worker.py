"""
Billing background worker — checks subscription expiries, sends renewal reminders,
downgrades expired plans.

Run via cron or APScheduler alongside the API:
    python -m app.workers.billing_worker
"""
import asyncio
import logging
from datetime import datetime, timedelta, timezone

from app.core.db.database import AsyncSessionLocal
from app.core.db.models import User, Subscription
from app.core.email.sender import send_renewal_reminder_email
from sqlalchemy import select

from app.config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("billing_worker")

REMINDER_DAYS = settings.BILLING_REMINDER_DAYS  # Send reminder N days before expiry
CHECK_INTERVAL_SECONDS = settings.BILLING_CHECK_INTERVAL_SECONDS  # Run every hour


async def check_renewals():
    logger.info("Running renewal check...")
    async with AsyncSessionLocal() as db:
        now = datetime.now(timezone.utc)

        # Find active subscriptions expiring soon
        for days in REMINDER_DAYS:
            threshold = now + timedelta(days=days)
            window_start = threshold - timedelta(hours=1)

            result = await db.execute(
                select(Subscription).where(
                    Subscription.status == "active",
                    Subscription.cancel_at_period_end == False,
                    Subscription.expires_at >= window_start,
                    Subscription.expires_at <= threshold,
                )
            )
            subs = result.scalars().all()

            for sub in subs:
                user = await db.get(User, sub.user_id)
                if user:
                    try:
                        await send_renewal_reminder_email(
                            to=user.email,
                            name=user.name,
                            plan=sub.plan,
                            days_until_expiry=days,
                        )
                        logger.info(f"Sent {days}-day renewal reminder to {user.email}")
                    except Exception as e:
                        logger.error(f"Failed to send renewal email: {e}")

        # Downgrade expired subscriptions (with 3-day grace period)
        grace_cutoff = now - timedelta(days=settings.BILLING_GRACE_DAYS)
        expired_result = await db.execute(
            select(Subscription).where(
                Subscription.status == "active",
                Subscription.expires_at <= grace_cutoff,
            )
        )
        expired_subs = expired_result.scalars().all()

        for sub in expired_subs:
            sub.status = "expired"
            user = await db.get(User, sub.user_id)
            if user:
                user.plan = "free"
                logger.info(f"Downgraded user {user.email} to free (subscription expired)")

                # Disable projects that exceed free limits
                from app.core.db.models import Project, HostedBot
                from sqlalchemy import update
                from app.config import PLAN_LIMITS

                # Disable hosted bots (free: 0)
                hosted_result = await db.execute(
                    select(HostedBot)
                    .join(Project, HostedBot.project_id == Project.id)
                    .where(Project.user_id == user.id, Project.deleted_at.is_(None))
                )
                bots = hosted_result.scalars().all()
                for bot in bots:
                    bot.is_active = False

        await db.commit()
    logger.info("Renewal check complete")


async def run_billing_worker():
    logger.info("Billing worker started")
    while True:
        try:
            await check_renewals()
        except Exception as e:
            logger.error(f"Billing worker error: {e}", exc_info=True)
        await asyncio.sleep(CHECK_INTERVAL_SECONDS)


if __name__ == "__main__":
    asyncio.run(run_billing_worker())
