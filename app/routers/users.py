"""User profile, usage, and plan management endpoints."""
from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func

from app.core.db.database import get_db
from app.core.db.models import User, Project, MonthlyUsage
from app.core.db.schemas import UserResponse, UsageResponse
from app.core.auth.dependencies import get_current_active_user
from app.config import PLAN_LIMITS

router = APIRouter()


@router.get("/me", response_model=UserResponse)
async def get_me(user: User = Depends(get_current_active_user)):
    return user


@router.put("/me")
async def update_me(
    name: str | None = None,
    avatar_url: str | None = None,
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    if name is not None:
        user.name = name
    if avatar_url is not None:
        user.avatar_url = avatar_url
    return UserResponse.model_validate(user)


@router.delete("/me", status_code=204)
async def delete_me(
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    user.deleted_at = datetime.now(timezone.utc)
    return


@router.get("/me/usage", response_model=UsageResponse)
async def get_usage(
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    year_month = datetime.now(timezone.utc).strftime("%Y-%m")
    usage = await db.scalar(
        select(MonthlyUsage).where(
            MonthlyUsage.user_id == user.id,
            MonthlyUsage.year_month == year_month,
        )
    )
    total_tokens = usage.total_tokens if usage else 0
    token_limit = PLAN_LIMITS[user.plan]["monthly_tokens"]
    return UsageResponse(
        year_month=year_month,
        total_tokens=total_tokens,
        total_queries=usage.total_queries if usage else 0,
        token_limit=int(token_limit),
        tokens_remaining=max(0, int(token_limit) - total_tokens),
    )


@router.get("/me/projects")
async def get_projects(
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Project).where(
            Project.user_id == user.id,
            Project.deleted_at.is_(None),
        )
    )
    projects = result.scalars().all()
    return [
        {
            "id": p.id,
            "name": p.name,
            "type": p.type,
            "status": p.status,
            "created_at": p.created_at,
        }
        for p in projects
    ]
