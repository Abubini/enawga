"""Billing router: subscription management (Telebirr is switched off until BILLING_PAYMENT_ENABLED=true)."""
import logging
import math
from datetime import timedelta

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings, PLAN_LIMITS
from app.core import billing
from app.core.auth.dependencies import get_current_active_user
from app.core.db.database import get_db
from app.core.db.models import User, Subscription
from app.core.db.schemas import (
    CreatePaymentRequest, CurrentSubscriptionResponse, ResourceSelection, SubscribeResponse, SubscriptionResponse,
)
from app.core.email.sender import send_plan_activation_email


from app.core.entitlements import KINDS, LIMIT_KEYS, apply_limits, load_resources, usage_by_namespace


router = APIRouter()
logger = logging.getLogger(__name__)

MESSAGES = {
    "activated": "Your plan is now active.",
    "upgraded": "Upgraded! Your new plan is active now.",
    "renewed": "Your plan has been renewed.",
    "renewal_scheduled": "Renewal confirmed. It starts when the current period ends.",
    "scheduled": "Done. Your new plan starts when the current period ends.",
}


async def _send_activation_email(to: str, name: str, plan: str, expires: str) -> None:
    try:
        await send_plan_activation_email(to, name, plan, expires)
    except Exception:
        logger.exception("Activation e-mail failed")  # never fail the subscription because of e-mail


@router.post("/subscribe", response_model=SubscribeResponse)
async def subscribe(
    body: CreatePaymentRequest,
    background: BackgroundTasks,
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    if settings.BILLING_PAYMENT_ENABLED:
        raise HTTPException(409, "Payment is required. Please use the checkout.")
    outcome, sub = await billing.subscribe(db, user.id, body.plan, body.billing_cycle)
    await db.commit()
    if sub.status == "active":
        background.add_task(_send_activation_email, user.email, user.name, sub.plan,
                            sub.expires_at.strftime("%d %b %Y"))
    return SubscribeResponse(
        outcome=outcome, message=MESSAGES[outcome], subscription=SubscriptionResponse.model_validate(sub))


@router.post("/create-payment")
async def create_payment(body: CreatePaymentRequest, user: User = Depends(get_current_active_user)):
    raise HTTPException(503, "Telebirr payment is not available yet.")


@router.get("/subscription", response_model=CurrentSubscriptionResponse | None)
async def get_subscription(
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    locked = await billing.lock_user(db, user.id)
    await billing.sync_user(db, locked)
    sub = await billing.get_subscription(db, user.id)
    if not sub:
        return None
    queued = await billing.get_subscription(db, user.id, "scheduled")
    paused = await billing.get_paused(db, user.id)
    now = billing.utcnow()
    return CurrentSubscriptionResponse(
        **SubscriptionResponse.model_validate(sub).model_dump(),
        days_left=max(0, math.ceil((sub.expires_at - now) / timedelta(days=1))),
        in_grace=sub.expires_at <= now,
        grace_ends_at=billing.paid_until(sub),
        can_renew=queued is None and paused is None and now >= billing.renewable_from(sub),
        paused_plan=paused.plan if paused else None,
        paused_days=math.ceil(paused.remaining_seconds / 86400) if paused else 0,
        paused_cancelled=bool(paused and paused.cancel_at_period_end),
        renewable_from=billing.renewable_from(sub),
        scheduled=SubscriptionResponse.model_validate(queued) if queued else None,
    )


async def _locked_active(db: AsyncSession, user_id: str) -> Subscription:
    user = await billing.lock_user(db, user_id)
    await billing.sync_user(db, user)
    sub = await billing.get_subscription(db, user_id)
    if not sub:
        raise HTTPException(404, "No active subscription found")
    return sub

async def _own_subscription(db: AsyncSession, user_id: str) -> Subscription:
    """What the user subscribed to: the active one, or the one paused under an admin grant."""
    sub = await _locked_active(db, user_id)
    if sub.source == "admin":
        sub = await billing.get_paused(db, user_id)
        if not sub:
            raise HTTPException(409, "A complimentary plan has nothing to cancel.")
    return sub

@router.post("/cancel")
async def cancel_subscription(
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    sub = await _own_subscription(db, user.id)
    queued = await billing.get_subscription(db, user.id, "scheduled")
    if queued and sub.status == "active":
        queued.status = "cancelled"
    if not sub.cancel_at_period_end:
        sub.cancel_at_period_end = True
        billing.notify(db, user.id, "Subscription cancelled",
                       f"You keep {sub.plan.title()} until {sub.expires_at:%d %b %Y}.", subscription_id=sub.id)
    await db.flush()
    await billing.sync_user(db, await billing.lock_user(db, user.id))  # ends at once if already past expiry
    return {"message": f"Your {sub.plan.title()} plan won't continue after its paid time ends."}


@router.post("/resume")
async def resume_subscription(
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    sub = await _own_subscription(db, user.id)
    sub.cancel_at_period_end = False
    return {"message": "Your subscription has been resumed."}


@router.delete("/scheduled")
async def remove_scheduled(
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    await _locked_active(db, user.id)
    queued = await billing.get_subscription(db, user.id, "scheduled")
    if not queued:
        raise HTTPException(404, "There is no upcoming plan to remove")
    queued.status = "cancelled"
    return {"message": "Upcoming plan removed."}


@router.get("/history", response_model=list[SubscriptionResponse])
async def get_billing_history(
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Subscription).where(Subscription.user_id == user.id).order_by(Subscription.created_at.desc())
    )
    return result.scalars().all()

async def _resources_payload(db: AsyncSession, user: User, with_usage: bool = True) -> dict:
    resources = await load_resources(db, user)
    usage = await usage_by_namespace(db, resources) if with_usage else {}
    limits = {k: PLAN_LIMITS[user.plan][LIMIT_KEYS[k]] for k in KINDS}
    return {
        "plan": user.plan,
        "limits": {k: None if v == float("inf") else v for k, v in limits.items()},  # null = unlimited
        "over_limit": any(len(resources[k]) > limits[k] for k in KINDS),
        "items": {k: [{
            "id": i.project.id,
            "name": i.obj.name if k == "hosted" else i.project.name,
            "live": i.live,
            "from_github": i.project.type == "github",
            "repo_id": i.obj.id if k == "github" else None,
            "tokens_30d": usage.get(i.project.namespace_id, {}).get("tokens_30d", 0),
        } for i in resources[k]] for k in KINDS},
    }


@router.get("/resources")
async def get_resources(
    usage: bool = False,
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    """Called on every dashboard page, so it is read-only and cheap unless something needs fixing."""
    data = await _resources_payload(db, user, with_usage=usage)
    # Everything fits again (e.g. after deleting some): switch it all back on
    if not data["over_limit"] and user.plan != "free" \
            and any(not i["live"] for items in data["items"].values() for i in items):
        locked = await billing.lock_user(db, user.id)
        await apply_limits(db, locked)
        data = await _resources_payload(db, locked, with_usage=usage)
    return data

@router.put("/resources")
async def choose_resources(
    body: ResourceSelection,
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    locked = await billing.lock_user(db, user.id)
    await billing.sync_user(db, locked)
    resources = await load_resources(db, locked)
    chosen = {"github": set(body.github), "hosted": set(body.hosted), "api": set(body.api)}
    for kind in KINDS:
        limit = PLAN_LIMITS[locked.plan][LIMIT_KEYS[kind]]
        if chosen[kind] - {i.project.id for i in resources[kind]}:
            raise HTTPException(404, "One of the selected items no longer exists. Refresh the page.")
        if len(chosen[kind]) > limit:
            raise HTTPException(403, f"Your plan allows {int(limit)} live {LIMIT_KEYS[kind].replace('_', ' ')}.")
        for item in resources[kind]:
            if kind != "github" and item.project.type == "github" and item.project.id in chosen[kind] \
                    and item.project.id not in chosen["github"]:
                raise HTTPException(400, f"Keep the repository '{item.project.name}' live to use what is built on it.")
    for kind in KINDS:
        for item in resources[kind]:
            item.set_live(item.project.id in chosen[kind])
    await db.flush()
    return await _resources_payload(db, locked)