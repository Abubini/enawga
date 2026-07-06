"""Billing router: Telebirr payments, subscription management."""
import uuid
from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.core.db.database import get_db
from app.core.db.models import User, Subscription
from app.core.db.schemas import CreatePaymentRequest, PaymentResponse, SubscriptionResponse
from app.core.auth.dependencies import get_current_active_user
from app.core.telebirr_client.client import telebirr_client, PLAN_PRICES

router = APIRouter()


@router.post("/create-payment", response_model=PaymentResponse)
async def create_payment(
    body: CreatePaymentRequest,
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    result = await telebirr_client.create_payment(body.plan, body.billing_cycle, user.id)

    plan_key = f"{body.plan}_{body.billing_cycle}"
    amount = float(PLAN_PRICES.get(plan_key, "0"))

    sub = Subscription(
        id=str(uuid.uuid4()),
        user_id=user.id,
        plan=body.plan,
        amount_etb=amount,
        out_trade_no=result["out_trade_no"],
        status="pending",
    )
    db.add(sub)
    await db.flush()

    return PaymentResponse(**result)


@router.get("/subscription", response_model=SubscriptionResponse | None)
async def get_subscription(
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    sub = await db.scalar(
        select(Subscription).where(
            Subscription.user_id == user.id,
            Subscription.status.in_(["active", "pending"]),
        ).order_by(Subscription.created_at.desc())
    )
    if not sub:
        return None
    return SubscriptionResponse.model_validate(sub)


@router.post("/cancel")
async def cancel_subscription(
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    sub = await db.scalar(
        select(Subscription).where(
            Subscription.user_id == user.id,
            Subscription.status == "active",
        ).order_by(Subscription.created_at.desc())
    )
    if not sub:
        raise HTTPException(status_code=404, detail="No active subscription found")
    sub.cancel_at_period_end = True
    return {"message": "Subscription will be cancelled at the end of the current period"}


@router.get("/history")
async def get_billing_history(
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Subscription)
        .where(Subscription.user_id == user.id)
        .order_by(Subscription.created_at.desc())
    )
    subs = result.scalars().all()
    return [SubscriptionResponse.model_validate(s) for s in subs]
