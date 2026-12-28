"""Account lifecycle: suspend / unsuspend (reversible) and permanent deletion (not reversible)."""
import asyncio
import hashlib
import logging
import secrets
from datetime import datetime, timezone

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.core import billing
from app.core.db.database import AsyncSessionLocal
from app.core.db.models import (
    APIKey, ChatLog, Document, GitHubChunk, GitHubCommitEvent, GitHubDocFile, GitHubRepo, HostedBot,
    MonthlyUsage, Notification, Project, Subscription, User,
)
from app.core.email.sender import send_email
from app.core.entitlements import apply_limits
from app.core.rag.bm25 import delete_bm25_index
from app.core.rag.vector_store import get_qdrant_client
from app.core.redis_client import get_redis
from app.core.security import revoke_sessions
from app.core.storage.r2 import get_r2_client

logger = logging.getLogger(__name__)


async def create_reset_link(user_id: str) -> str:
    token = secrets.token_hex(32)
    redis = await get_redis()
    await redis.set(f"reset:{hashlib.sha256(token.encode()).hexdigest()}", user_id,
                    ex=settings.PASSWORD_RESET_TTL_SECONDS)
    return f"{settings.FRONTEND_URL}/reset-password?token={token}"


async def suspend(db: AsyncSession, user: User, reason: str) -> None:
    """Block sign-in and take everything offline. Nothing is deleted."""
    user.suspended_at = user.suspended_at or datetime.now(timezone.utc)
    user.suspension_reason = reason
    await apply_limits(db, user)
    await db.commit()
    await revoke_sessions(user.id)


async def unsuspend(db: AsyncSession, user: User, extend_subscription: bool) -> str | None:
    """Restore access. Returns a password-reset link if the user has a password to replace."""
    if extend_subscription:  # give back the paid time lost while suspended
        lost = datetime.now(timezone.utc) - user.suspended_at
        subs = (await db.execute(select(Subscription).where(
            Subscription.user_id == user.id, Subscription.status.in_(("active", "scheduled"))))).scalars().all()
        for sub in subs:
            sub.expires_at += lost
            if sub.status == "scheduled":
                sub.starts_at += lost
    user.suspended_at = user.suspension_reason = None
    user.must_change_password = bool(user.password_hash)
    await db.flush()
    await billing.sync_user(db, user)
    await apply_limits(db, user)
    await db.commit()
    return await create_reset_link(user.id) if user.must_change_password else None


async def request_deletion(db: AsyncSession, user: User) -> None:
    """Lock the account at once. purge_user() then erases it and can safely be retried."""
    user.purge_requested_at = datetime.now(timezone.utc)
    await apply_limits(db, user)
    await db.commit()
    await revoke_sessions(user.id)


async def _delete_stored_files(paths: list[str]) -> None:
    client = get_r2_client()
    for i in range(0, len(paths), 1000):  # storage API limit per request
        result = await asyncio.to_thread(
            client.delete_objects, Bucket=settings.R2_BUCKET_NAME,
            Delete={"Objects": [{"Key": p} for p in paths[i:i + 1000]]})
        if result.get("Errors"):
            raise RuntimeError(f"File deletion failed: {result['Errors'][:3]}")


async def _purge(user_id: str) -> None:
    async with AsyncSessionLocal() as db:
        user = await db.get(User, user_id)
        if not user or not user.purge_requested_at:
            return
        email = user.email
        projects = (await db.execute(
            select(Project.id, Project.namespace_id).where(Project.user_id == user_id))).all()
        project_ids = [p.id for p in projects]
        namespaces = [p.namespace_id for p in projects]
        documents = (await db.execute(
            select(Document.id, Document.storage_path).where(Document.project_id.in_(project_ids)))).all()

    # 1. External data first. Any failure stops here, the database rows remain, and we retry later.
    qdrant, redis = get_qdrant_client(), await get_redis()
    for namespace in namespaces:
        if await qdrant.collection_exists(namespace):
            await qdrant.delete_collection(namespace)
        await delete_bm25_index(namespace)
        await redis.delete(f"rag:ver:{namespace}")
    await _delete_stored_files([d.storage_path for d in documents if d.storage_path])
    for doc in documents:
        await redis.delete(f"progress:{doc.id}", f"ingest_payload:{doc.id}")
    await revoke_sessions(user_id)

    # 2. Database rows, children first, in one transaction.
    repos = select(GitHubRepo.id).where(GitHubRepo.project_id.in_(project_ids))
    files = select(GitHubDocFile.id).where(GitHubDocFile.repo_id.in_(repos))
    async with AsyncSessionLocal() as db:
        for statement in (
            delete(GitHubChunk).where(GitHubChunk.doc_file_id.in_(files)),
            delete(GitHubDocFile).where(GitHubDocFile.repo_id.in_(repos)),
            delete(GitHubCommitEvent).where(GitHubCommitEvent.repo_id.in_(repos)),
            delete(GitHubRepo).where(GitHubRepo.project_id.in_(project_ids)),
            delete(HostedBot).where(HostedBot.project_id.in_(project_ids)),
            delete(APIKey).where(APIKey.project_id.in_(project_ids)),
            delete(Document).where(Document.project_id.in_(project_ids)),
            delete(ChatLog).where(ChatLog.namespace_id.in_(namespaces)),
            delete(Project).where(Project.id.in_(project_ids)),
            delete(MonthlyUsage).where(MonthlyUsage.user_id == user_id),
            delete(Subscription).where(Subscription.user_id == user_id),
            delete(Notification).where(Notification.user_id == user_id),
            delete(User).where(User.id == user_id),
        ):
            await db.execute(statement.execution_options(synchronize_session=False))
        await db.commit()
    logger.info(f"Account {user_id} permanently deleted")
    try:
        await send_email(to=email, subject="Your Enawga account was deleted",
                         html="<p>Your account and its data have been permanently deleted.</p>")
    except Exception:
        logger.warning("Could not send the deletion confirmation e-mail")


async def purge_user(user_id: str) -> None:
    try:
        await _purge(user_id)
    except Exception:
        logger.exception(f"Could not finish deleting account {user_id}; the billing worker will retry")


async def purge_pending() -> None:
    async with AsyncSessionLocal() as db:
        ids = (await db.execute(select(User.id).where(User.purge_requested_at.is_not(None)))).scalars().all()
    for user_id in ids:
        await purge_user(user_id)