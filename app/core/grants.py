"""
Admin-granted (complimentary) plans.

A grant never destroys what the user subscribed to: their own subscription is PAUSED with its remaining time and
resumes when the grant expires or is revoked. Admins can only revoke grants, never a user's own subscription.
"""
from fastapi import HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.core import billing
from app.core.db.models import Subscription, User

DURATION_DAYS = {1: 30, 3: 90, 6: 180, 12: 365}  # months -> days, same month length as paid plans


async def grant_plan(db: AsyncSession, user: User, plan: str, months: int, reason: str | None) -> Subscription:
    """`user` must be locked (billing.lock_user)."""
    if user.suspended_at:
        raise HTTPException(409, "Unsuspend this user first.")
    await billing.sync_user(db, user)
    active = await billing.get_subscription(db, user.id)
    queued = await billing.get_subscription(db, user.id, "scheduled")
    paused = await billing.get_paused(db, user.id)

    own = paused if paused else active if active and active.source == "user" else None
    if own and billing.rank(plan) < billing.rank(own.plan):
        raise HTTPException(409, f"The user subscribed to {own.plan.title()} themselves; you can't go below it.")

    now = billing.utcnow()
    if active and active.source == "admin":
        if billing.rank(plan) < billing.rank(active.plan) and not reason:
            raise HTTPException(422, "A reason is required to lower a granted plan.")
        active.status, active.ended_reason = "replaced", reason
    elif active:
        remaining = int((active.expires_at - now).total_seconds())
        if remaining > 0:  # park the paid plan
            active.status, active.remaining_seconds = "paused", remaining
            if queued:
                queued.status = "paused"
        else:  # already lapsed (grace period): nothing left to preserve
            active.status = "expired"
    if queued and queued.status == "scheduled":
        queued.status = "cancelled"  # a plan the user had lined up to follow the previous grant
    await db.flush()

    grant = billing.new_subscription(user.id, plan, "gift", "active", now, days=DURATION_DAYS[months])
    grant.source, grant.admin_reason = "admin", reason
    db.add(grant)
    await billing.apply_plan(db, user, plan)
    billing.notify(db, user.id, f"You've been given the {plan.title()} plan",
                   f"It is free of charge until {grant.expires_at:%d %b %Y}."
                   + (" Your paid plan is paused and keeps its remaining days." if own else ""),
                   subscription_id=grant.id)
    await db.flush()
    return grant


async def revoke_grant(db: AsyncSession, user: User, reason: str) -> str:
    """End the granted plan now. Returns the plan the user is on afterwards. `user` must be locked."""
    await billing.sync_user(db, user)
    active = await billing.get_subscription(db, user.id)
    if active and active.source == "admin":
        queued = await billing.get_subscription(db, user.id, "scheduled")
        if queued:  # was due after the grant; the user can subscribe again
            queued.status = "cancelled"
        active.status, active.ended_reason = "revoked", reason
        active.expires_at = billing.utcnow()
        await db.flush()
        await billing.fall_back(db, user)
    elif not active and user.plan != "free":  # plan set by an admin before grants existed
        await billing.apply_plan(db, user, "free")
    else:
        raise HTTPException(409, "This user has no granted plan. Their own subscription can't be changed by an admin.")
    billing.notify(db, user.id, "Your complimentary plan ended",
                   f"Reason: {reason}. You are now on the {user.plan.title()} plan.")
    await db.flush()
    return user.plan