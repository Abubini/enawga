"""Subscription rules. Every change to a user's plan goes through this module.

Invariants (also enforced by the database): per user at most ONE 'active' and at most ONE 'scheduled' subscription.
Functions here never commit; the caller owns the transaction.
"""
import uuid
from datetime import datetime, timedelta, timezone

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings, PLAN_HIERARCHY
from app.core.db.models import Notification, Subscription, User
from app.core.entitlements import apply_limits


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def period(cycle: str) -> timedelta:
    return timedelta(days=365 if cycle == "annual" else 30)


def rank(plan: str) -> int:
    return PLAN_HIERARCHY.index(plan)


def paid_until(sub: Subscription) -> datetime:
    """Cancelled plans stop at expiry; lapsed (not cancelled) plans get the grace period."""
    if sub.cancel_at_period_end:
        return sub.expires_at
    return sub.expires_at + timedelta(days=settings.BILLING_GRACE_DAYS)


def renewable_from(sub: Subscription) -> datetime:
    return sub.expires_at - timedelta(days=settings.BILLING_RENEWAL_WINDOW_DAYS)


def notify(db: AsyncSession, user_id: str, title: str, body: str, **meta) -> None:
    db.add(Notification(user_id=user_id, type="billing", title=title, body=body, notification_metadata=meta))


async def lock_user(db: AsyncSession, user_id: str) -> User:
    """Row lock: two clicks, two tabs or the worker can't change one user's subscription at the same time."""
    return await db.scalar(
        select(User).where(User.id == user_id).with_for_update().execution_options(populate_existing=True)
    )


async def get_subscription(db: AsyncSession, user_id: str, status: str = "active") -> Subscription | None:
    return await db.scalar(
        select(Subscription).where(Subscription.user_id == user_id, Subscription.status == status)
    )


async def apply_plan(db: AsyncSession, user: User, plan: str) -> None:
    """Set the plan and pause / resume chatbots, APIs and repo syncs to fit it."""
    user.plan = plan
    paused = await apply_limits(db, user)
    if paused and plan != "free":
        notify(db, user.id, "Choose what stays live",
               f"Your {plan.title()} plan can't run everything you have, so {paused} item(s) are paused. "
               "We kept your busiest ones; change this under Live resources.")


async def sync_user(db: AsyncSession, user: User) -> None:
    """Apply whatever is due: start a scheduled subscription or expire a lapsed one. Safe to call repeatedly."""
    if user.suspended_at:
        return  # frozen until the account is restored
    now = utcnow()
    active = await get_subscription(db, user.id)
    queued = await get_subscription(db, user.id, "scheduled")

    if queued and queued.starts_at <= now and (not active or active.expires_at <= now):
        if active:
            active.status = "expired"
            await db.flush()  # free the "one active" slot first
        queued.status = "active"
        queued.activated_at = now
        await apply_plan(db, user, queued.plan)
        notify(db, user.id, f"{queued.plan.title()} period started",
               f"Your {queued.plan.title()} plan is active until {queued.expires_at:%d %b %Y}.",
               subscription_id=queued.id)
    elif active and not queued and paid_until(active) <= now:
        active.status = "expired"
        await apply_plan(db, user, "free")
        notify(db, user.id, "Subscription expired",
               f"Your {active.plan.title()} plan has ended and your account is now on the Free plan.",
               subscription_id=active.id)
    await db.flush()


def _new_subscription(user_id, plan, cycle, status, starts_at) -> Subscription:
    return Subscription(
        id=str(uuid.uuid4()), user_id=user_id, plan=plan, billing_cycle=cycle, status=status,
        amount_etb=0,  # no money is collected while payments are switched off
        out_trade_no=f"free-{uuid.uuid4().hex}",
        starts_at=starts_at, expires_at=starts_at + period(cycle),
        activated_at=utcnow() if status == "active" else None,
        cancel_at_period_end=False, reminders_sent={},
    )


async def subscribe(db: AsyncSession, user_id: str, plan: str, cycle: str) -> tuple[str, Subscription]:
    """
    free -> paid ............ starts now
    higher plan ............. starts now and replaces the current one
    same plan and cycle ..... renewal, only near the end; starts when the current period ends
    lower plan / new cycle .. starts when the current period ends
    """
    user = await lock_user(db, user_id)
    await sync_user(db, user)
    active = await get_subscription(db, user_id)
    queued = await get_subscription(db, user_id, "scheduled")
    now = utcnow()
    start = now
    outcome = "activated"

    if active and rank(plan) > rank(active.plan):
        outcome = "upgraded"
        active.status = "replaced"
        if queued:
            queued.status = "cancelled"
    elif active:
        same = (plan, cycle) == (active.plan, active.billing_cycle)
        if active.expires_at <= now:  # grace period
            active.status = "expired"
            if same:  # a late renewal continues from the old end date, so grace days aren't free
                outcome, start = "renewed", active.expires_at
        else:
            if queued:
                raise HTTPException(409, "You already have an upcoming plan. Remove it before choosing another.")
            if same and now < renewable_from(active):
                raise HTTPException(
                    409, f"You're already on this plan. You can renew from {renewable_from(active):%d %b %Y}.")
            active.cancel_at_period_end = False
            sub = _new_subscription(user_id, plan, cycle, "scheduled", active.expires_at)
            db.add(sub)
            notify(db, user_id, "Plan change scheduled",
                   f"{plan.title()} ({cycle}) will start on {sub.starts_at:%d %b %Y}.", subscription_id=sub.id)
            await db.flush()
            return ("renewal_scheduled" if same else "scheduled"), sub

    await db.flush()  # free the "one active" slot before inserting
    sub = _new_subscription(user_id, plan, cycle, "active", start)
    db.add(sub)
    await apply_plan(db, user, plan)
    notify(db, user_id, f"{plan.title()} plan active",
           f"Your {plan.title()} plan is active until {sub.expires_at:%d %b %Y}.", subscription_id=sub.id)
    await db.flush()
    return outcome, sub