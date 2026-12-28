"""Internal admin endpoints — protected by admin secret header."""
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Header, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, text, or_
from datetime import datetime, timezone

from app.core.db.database import get_db
from app.core.db.models import User, Project, Document, Subscription
from app.config import settings

import secrets
from html import escape
from app.core import account, billing, grants
from app.core.email.sender import send_email
from app.core.db.schemas import GrantPlanRequest, RevokeGrantRequest

router = APIRouter()


def require_admin_key(x_admin_key: str = Header(...)):
    # The JWT signing key must not travel over the network; it is only accepted outside production
    expected = settings.ADMIN_API_KEY or ("" if settings.APP_ENV == "production" else settings.SECRET_KEY)
    if not expected or not secrets.compare_digest(x_admin_key.encode(), expected.encode()):
        raise HTTPException(status_code=403, detail="Invalid admin key")


@router.get("/stats")
async def platform_stats(
    _=Depends(require_admin_key),
    db: AsyncSession = Depends(get_db),
):
    user_count = await db.scalar(select(func.count(User.id)).where(User.suspended_at.is_(None)))
    project_count = await db.scalar(select(func.count(Project.id)).where(Project.deleted_at.is_(None)))
    doc_count = await db.scalar(select(func.count(Document.id)))
    active_subs = await db.scalar(
        select(func.count(Subscription.id)).where(Subscription.status == "active")
    )
    plan_dist = await db.execute(
        select(User.plan, func.count(User.id)).group_by(User.plan)
    )
    plans = {row[0]: row[1] for row in plan_dist.fetchall()}

    return {
        "users": user_count,
        "projects": project_count,
        "documents": doc_count,
        "active_subscriptions": active_subs,
        "plan_distribution": plans,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.get("/users")
async def list_users(
    page: int = 1,
    limit: int = 50,
    plan: str | None = None,
    q: str | None = None,
    _=Depends(require_admin_key),
    db: AsyncSession = Depends(get_db),
):
    query = select(User).order_by(User.created_at.desc())
    if plan:
        query = query.where(User.plan == plan)
    if q:
        query = query.where(or_(User.email.icontains(q, autoescape=True), User.name.icontains(q, autoescape=True)))
    page, limit = max(page, 1), min(max(limit, 1), 100)
    users = (await db.execute(query.offset((page - 1) * limit).limit(limit))).scalars().all()
    subs: dict[str, dict] = {}
    for sub in (await db.execute(select(Subscription).where(
            Subscription.user_id.in_([u.id for u in users]),
            Subscription.status.in_(("active", "paused")), Subscription.activated_at.is_not(None)))).scalars():
        subs.setdefault(sub.user_id, {})["grant" if sub.source == "admin" else "paid"] = sub

    def row(u: User) -> dict:
        grant, paid = subs.get(u.id, {}).get("grant"), subs.get(u.id, {}).get("paid")
        return {
            "id": u.id,
            "email": u.email,
            "name": u.name,
            "plan": u.plan,
            "is_verified": u.is_verified,
            "created_at": u.created_at.isoformat(),
            "suspended_at": u.suspended_at.isoformat() if u.suspended_at else None,
            "suspension_reason": u.suspension_reason,
            "paid_plan": paid.plan if paid else None,
            "grant_expires_at": grant.expires_at.isoformat() if grant else None,
            "revocable": bool(grant) or (u.plan != "free" and not paid),
        }

    return [row(u) for u in users]


async def _target(db: AsyncSession, user_id: str) -> User:
    user = await billing.lock_user(db, user_id)
    if not user or user.purge_requested_at:
        raise HTTPException(status_code=404, detail="User not found")
    return user


@router.post("/users/{user_id}/suspend")
async def admin_suspend_user(
    user_id: str,
    background: BackgroundTasks,
    reason: str = Query(..., min_length=3, max_length=500),
    _=Depends(require_admin_key),
    db: AsyncSession = Depends(get_db),
):
    user = await _target(db, user_id)
    await account.suspend(db, user, reason)
    background.add_task(send_email, to=user.email, subject="Your Enawga account is suspended",
                        html=f"<p>Your account has been suspended.</p><p>Reason: {escape(reason)}</p>")
    return {"message": "User suspended"}


@router.post("/users/{user_id}/unsuspend")
async def admin_unsuspend_user(
    user_id: str,
    background: BackgroundTasks,
    extend_subscription: bool = True,
    _=Depends(require_admin_key),
    db: AsyncSession = Depends(get_db),
):
    user = await _target(db, user_id)
    if not user.suspended_at:
        raise HTTPException(status_code=409, detail="User is not suspended")
    link = await account.unsuspend(db, user, extend_subscription)
    action = (f'<p><a href="{link}">Set a new password</a> to sign in.</p>' if link
              else "<p>You can sign in with Google again.</p>")
    background.add_task(send_email, to=user.email, subject="Your Enawga account is active again",
                        html="<p>Your suspension has ended.</p>" + action)
    return {"message": "User restored"}



@router.post("/users/{user_id}/grant")
async def admin_grant_plan(
    user_id: str,
    body: GrantPlanRequest,
    background: BackgroundTasks,
    _=Depends(require_admin_key),
    db: AsyncSession = Depends(get_db),
):
    user = await _target(db, user_id)
    grant = await grants.grant_plan(db, user, body.plan, body.months, (body.reason or "").strip() or None)
    await db.commit()
    note = f"<p>{escape(grant.admin_reason)}</p>" if grant.admin_reason else ""
    background.add_task(
        send_email, to=user.email, subject=f"You've been given the Enawga {body.plan.title()} plan",
        html=f"<p>Enjoy the {body.plan.title()} plan free of charge until {grant.expires_at:%d %b %Y}.</p>{note}")
    return {"plan": user.plan, "expires_at": grant.expires_at}


@router.post("/users/{user_id}/revoke-grant")
async def admin_revoke_grant(
    user_id: str,
    body: RevokeGrantRequest,
    background: BackgroundTasks,
    _=Depends(require_admin_key),
    db: AsyncSession = Depends(get_db),
):
    user = await _target(db, user_id)
    plan = await grants.revoke_grant(db, user, body.reason.strip())
    await db.commit()
    background.add_task(
        send_email, to=user.email, subject="Your complimentary Enawga plan has ended",
        html=f"<p>Your complimentary plan has ended.</p><p>Reason: {escape(body.reason)}</p>"
             f"<p>You are now on the {plan.title()} plan. Nothing was deleted.</p>")
    return {"plan": plan}

@router.delete("/users/{user_id}", status_code=202)
async def admin_delete_user(
    user_id: str,
    confirm_email: str,
    background: BackgroundTasks,
    _=Depends(require_admin_key),
    db: AsyncSession = Depends(get_db),
):
    """PERMANENT. Use suspend for anything reversible."""
    user = await db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    if confirm_email.strip().lower() != user.email:
        raise HTTPException(status_code=400, detail="Confirmation email doesn't match")
    await account.request_deletion(db, await billing.lock_user(db, user_id))
    background.add_task(account.purge_user, user_id)
    return {"message": "Account is being permanently deleted"}


@router.get("/health/db")
async def db_health(_=Depends(require_admin_key), db: AsyncSession = Depends(get_db)):
    try:
        await db.execute(text("SELECT 1"))
        return {"status": "ok"}
    except Exception as e:
        return {"status": "error", "detail": str(e)}
