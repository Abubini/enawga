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
    """Cancelled and granted plans stop at expiry; lapsed paid plans get the grace period."""
    if sub.cancel_at_period_end or sub.source == "admin":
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


async def get_paused(db: AsyncSession, user_id: str) -> Subscription | None:
    """The user's own subscription, parked while an admin grant is running."""
    return await db.scalar(select(Subscription).where(
        Subscription.user_id == user_id, Subscription.status == "paused", Subscription.activated_at.is_not(None)))


async def fall_back(db: AsyncSession, user: User) -> Subscription | None:
    """After a grant ends: resume the paused paid plan with its remaining time, otherwise go Free."""
    paid = await get_paused(db, user.id)
    if not paid:
        await apply_plan(db, user, "free")
        return None
    paid.status = "active"
    paid.expires_at = utcnow() + timedelta(seconds=paid.remaining_seconds)
    paid.remaining_seconds, paid.reminders_sent = None, {}
    queued = await db.scalar(select(Subscription).where(
        Subscription.user_id == user.id, Subscription.status == "paused", Subscription.activated_at.is_(None)))
    if queued:  # move the upcoming change to the new end date
        queued.status, queued.starts_at = "scheduled", paid.expires_at
        queued.expires_at = paid.expires_at + period(queued.billing_cycle)
    await apply_plan(db, user, paid.plan)
    notify(db, user.id, f"Your {paid.plan.title()} plan has resumed",
           f"Your paid days were kept: it now ends on {paid.expires_at:%d %b %Y}.", subscription_id=paid.id)
    return paid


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
        await db.flush()
        if active.source == "admin" and await fall_back(db, user):
            await db.flush()
            return
        await apply_plan(db, user, "free")
        notify(db, user.id, "Subscription expired",
               f"Your {active.plan.title()} plan has ended and your account is now on the Free plan. "
               "Chatbots, APIs and repo syncs are paused; nothing was deleted.",
               subscription_id=active.id)
    await db.flush()


def new_subscription(user_id, plan, cycle, status, starts_at, days: int | None = None) -> Subscription:
    return Subscription(
        id=str(uuid.uuid4()), user_id=user_id, plan=plan, billing_cycle=cycle, status=status,
        amount_etb=0,  # no money is collected while payments are switched off
        out_trade_no=f"free-{uuid.uuid4().hex}",
        starts_at=starts_at, expires_at=starts_at + (timedelta(days=days) if days else period(cycle)),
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
        parked = (await db.execute(select(Subscription).where(
            Subscription.user_id == user_id, Subscription.status == "paused"))).scalars().all()
        for old in parked:  # same rule as any upgrade: the lower plan is replaced
            old.status = "replaced"
    elif active and active.source == "admin":
        if await get_paused(db, user_id):
            raise HTTPException(409, "Your paid plan resumes when the complimentary plan ends.")
        if queued:
            raise HTTPException(409, "You already have an upcoming plan. Remove it before choosing another.")
        if now < renewable_from(active):
            raise HTTPException(409, f"You have a complimentary plan. You can choose what follows it from "
                                     f"{renewable_from(active):%d %b %Y}.")
        sub = new_subscription(user_id, plan, cycle, "scheduled", active.expires_at)
        db.add(sub)
        notify(db, user_id, "Next plan scheduled",
               f"{plan.title()} ({cycle}) starts on {sub.starts_at:%d %b %Y}.", subscription_id=sub.id)
        await db.flush()
        return "scheduled", sub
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
            sub = new_subscription(user_id, plan, cycle, "scheduled", active.expires_at)
            db.add(sub)
            notify(db, user_id, "Plan change scheduled",
                   f"{plan.title()} ({cycle}) will start on {sub.starts_at:%d %b %Y}.", subscription_id=sub.id)
            await db.flush()
            return ("renewal_scheduled" if same else "scheduled"), sub

    await db.flush()  # free the "one active" slot before inserting
    sub = new_subscription(user_id, plan, cycle, "active", start)
    db.add(sub)
    await apply_plan(db, user, plan)
    notify(db, user_id, f"{plan.title()} plan active",
           f"Your {plan.title()} plan is active until {sub.expires_at:%d %b %Y}.", subscription_id=sub.id)
    await db.flush()
    return outcome, sub