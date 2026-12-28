"""User profile, usage, and plan management endpoints."""
from datetime import datetime, timezone
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Response
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func

from app.core.db.database import get_db
from app.core.db.models import User, Project, MonthlyUsage, GitHubRepo, Document
from app.core.db.schemas import UserResponse, UsageResponse, DeleteAccountRequest
from app.core.auth.dependencies import get_current_active_user
from app.config import PLAN_LIMITS
from app.core.github_source import publish_flags

from app.core.analytics import usage_totals
from app.core import billing
from app.core.account import purge_user, request_deletion
from app.core.auth.password import verify_password
from app.core.email.sender import send_email
from app.core.entitlements import load_resources
from app.core.security import check_code, issue_code
from app.middleware.rate_limit import check_rate_limit

router = APIRouter()

@router.get("/me", response_model=UserResponse)
async def get_me(user: User = Depends(get_current_active_user)):
    return user


@router.put("/me")
async def update_me(
    name: str | None = Query(None, min_length=1, max_length=100),
    avatar_url: str | None = Query(None, max_length=512, pattern="^https://"),
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    if name is not None:
        if not name.strip():
            raise HTTPException(422, "Name cannot be empty")
        user.name = name.strip()
    if avatar_url is not None:
        user.avatar_url = avatar_url
    return UserResponse.model_validate(user)


# ── Permanent account deletion: preview → e-mailed code → confirm ─────────────

@router.get("/me/deletion-preview")
async def deletion_preview(user: User = Depends(get_current_active_user), db: AsyncSession = Depends(get_db)):
    resources = await load_resources(db, user)
    documents = await db.scalar(select(func.count(Document.id)).join(Project, Document.project_id == Project.id)
                                .where(Project.user_id == user.id, Project.deleted_at.is_(None)))
    return {"plan": user.plan, "chatbots": len(resources["hosted"]), "api_projects": len(resources["api"]),
            "github_repos": len(resources["github"]), "documents": documents}


@router.post("/me/deletion-code")
async def send_deletion_code(user: User = Depends(get_current_active_user)):
    await check_rate_limit(f"ratelimit:deletion_code:{user.id}", 3, 3600, "code requests")
    code = await issue_code(f"delete:{user.id}", 900)
    await send_email(to=user.email, subject="Confirm permanent account deletion",
                     html=f"<p>Your confirmation code is <b>{code}</b> (valid 15 minutes).</p>"
                          "<p>If you didn't ask to delete your account, change your password now.</p>")
    return {"message": "Code sent to your email"}


@router.post("/me/delete", status_code=202)
async def delete_me(
    body: DeleteAccountRequest,
    background: BackgroundTasks,
    response: Response,
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    if body.confirm_email.strip().lower() != user.email:
        raise HTTPException(400, "The email address doesn't match your account.")
    if user.password_hash and not (body.password and verify_password(body.password, user.password_hash)):
        await check_rate_limit(f"ratelimit:deletion_password:{user.id}", 5, 900, "password attempts")
        raise HTTPException(400, "Password is incorrect")
    await check_code(f"delete:{user.id}", body.code)
    await request_deletion(db, await billing.lock_user(db, user.id))
    background.add_task(purge_user, user.id)
    response.delete_cookie("refresh_token", path="/auth")
    return {"message": "Your account is being permanently deleted."}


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
    flags = await publish_flags(db, [p.id for p in projects])
    usage = await usage_totals(db, [p.namespace_id for p in projects])   # tokens used by each project
    repo_ids = {}
    github_ids = [p.id for p in projects if p.type == "github"]
    if github_ids:
        rows = await db.execute(select(GitHubRepo.project_id, GitHubRepo.id).where(GitHubRepo.project_id.in_(github_ids)))
        repo_ids = {project_id: repo_id for project_id, repo_id in rows.all()}
    return [
        {
            "id": p.id,
            "name": p.name,
            "type": p.type,
            "status": p.status,
            "created_at": p.created_at,
            # A GitHub project can also be published as a hosted chatbot and/or a Plug & Play API
            "has_hosted_bot": p.type == "hosted" or flags[p.id]["hosted"],
            "has_api": p.type == "api" or flags[p.id]["api"],
            "repo_id": repo_ids.get(p.id),
            "tokens_month": usage.get(p.namespace_id, {}).get("tokens_month", 0),
            "conversations_month": usage.get(p.namespace_id, {}).get("conversations_month", 0),
        }
        for p in projects
    ]
