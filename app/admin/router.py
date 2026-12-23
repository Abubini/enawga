"""Internal admin endpoints — protected by admin secret header."""
from fastapi import APIRouter, Depends, HTTPException, Header
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, text, update
from datetime import datetime, timezone

from app.core.db.database import get_db
from app.core.db.models import User, Project, Document, Subscription
from app.config import settings

router = APIRouter()


def require_admin_key(x_admin_key: str = Header(...)):
    if x_admin_key != settings.SECRET_KEY:
        raise HTTPException(status_code=403, detail="Invalid admin key")


@router.get("/stats")
async def platform_stats(
    _=Depends(require_admin_key),
    db: AsyncSession = Depends(get_db),
):
    user_count = await db.scalar(select(func.count(User.id)).where(User.deleted_at.is_(None)))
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
    _=Depends(require_admin_key),
    db: AsyncSession = Depends(get_db),
):
    query = select(User).where(User.deleted_at.is_(None)).offset((page - 1) * limit).limit(limit)
    if plan:
        query = query.where(User.plan == plan)
    result = await db.execute(query)
    users = result.scalars().all()
    return [
        {
            "id": u.id,
            "email": u.email,
            "name": u.name,
            "plan": u.plan,
            "is_verified": u.is_verified,
            "created_at": u.created_at.isoformat(),
        }
        for u in users
    ]


@router.post("/users/{user_id}/set-plan")
async def admin_set_plan(
    user_id: str,
    plan: str,
    _=Depends(require_admin_key),
    db: AsyncSession = Depends(get_db),
):
    from app.config import PLAN_HIERARCHY
    if plan not in PLAN_HIERARCHY:
        raise HTTPException(status_code=400, detail=f"Invalid plan: {plan}")
    from app.core import billing
    user = await billing.lock_user(db, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    # The admin's choice replaces any subscription, otherwise the old one would block a new one
    await db.execute(update(Subscription)
                     .where(Subscription.user_id == user_id, Subscription.status.in_(("active", "scheduled")))
                     .values(status="cancelled"))
    await billing.apply_plan(db, user, plan)
    return {"user_id": user_id, "plan": plan}


@router.delete("/users/{user_id}")
async def admin_delete_user(
    user_id: str,
    _=Depends(require_admin_key),
    db: AsyncSession = Depends(get_db),
):
    user = await db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    user.deleted_at = datetime.now(timezone.utc)
    return {"message": f"User {user_id} soft-deleted"}


@router.get("/health/db")
async def db_health(_=Depends(require_admin_key), db: AsyncSession = Depends(get_db)):
    try:
        await db.execute(text("SELECT 1"))
        return {"status": "ok"}
    except Exception as e:
        return {"status": "error", "detail": str(e)}
