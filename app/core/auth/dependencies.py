import hashlib
from fastapi import Depends, HTTPException, Header, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from app.core.db.database import get_db
from app.core.db.models import User, Project, APIKey
from app.core.auth.jwt import decode_access_token
from app.config import PLAN_HIERARCHY


#added to test the swager authorization
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

from app.core.entitlements import require_api_live

# oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")
bearer_scheme = HTTPBearer()


# async def get_current_user(
#     token: str = Depends(oauth2_scheme),
#     db: AsyncSession = Depends(get_db),
# ) -> User:
#     payload = decode_access_token(token)
#     user = await db.get(User, payload["sub"])
#     if not user or user.deleted_at is not None:
#         raise HTTPException(status_code=401, detail="User not found")
#     return user

async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
    db: AsyncSession = Depends(get_db),
) -> User:
    token = credentials.credentials
    payload = decode_access_token(token)
    user = await db.get(User, payload["sub"])
    if not user or user.purge_requested_at:
        raise HTTPException(status_code=401, detail="User not found")
    if user.suspended_at:
        raise HTTPException(status_code=401, detail="Your account is suspended. Contact support.")
    return user


async def get_current_active_user(
    user: User = Depends(get_current_user),
) -> User:
    if not user.is_verified:
        raise HTTPException(status_code=403, detail="Email not verified")
    return user


def require_plan(minimum_plan: str):
    """Dependency factory that checks user has at least minimum_plan."""
    async def checker(user: User = Depends(get_current_active_user)) -> User:
        user_plan_idx = PLAN_HIERARCHY.index(user.plan) if user.plan in PLAN_HIERARCHY else 0
        min_plan_idx = PLAN_HIERARCHY.index(minimum_plan)
        if user_plan_idx < min_plan_idx:
            raise HTTPException(
                status_code=403,
                detail=f"This feature requires a {minimum_plan} plan or higher. Upgrade to access.",
            )
        return user
    return checker


async def get_project_from_api_key(
    x_api_key: str = Header(...),
    db: AsyncSession = Depends(get_db),
) -> Project:
    key_hash = hashlib.sha256(x_api_key.encode()).hexdigest()
    api_key = await db.scalar(select(APIKey).where(APIKey.key_hash == key_hash))
    if not api_key:
        raise HTTPException(status_code=401, detail="Invalid API key")

    from datetime import datetime, timezone
    from sqlalchemy import update
    await db.execute(
        update(APIKey).where(APIKey.id == api_key.id).values(last_used_at=datetime.now(timezone.utc))
    )

    project = await db.get(Project, api_key.project_id)
    if not project or project.deleted_at is not None:
        raise HTTPException(status_code=404, detail="Project not found")
    require_api_live(project)
    if not owner or owner.plan == "free":
        raise HTTPException(status_code=403, detail="This project's subscription is not active")
    return project


async def get_owned_project(
    project_id: str,
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> Project:
    project = await db.get(Project, project_id)
    if not project or project.deleted_at is not None:
        raise HTTPException(status_code=404, detail="Project not found")
    if project.user_id != user.id:
        raise HTTPException(status_code=403, detail="Access denied")
    return project
