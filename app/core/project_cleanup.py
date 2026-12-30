"""
Permanent removal of a deleted project (chatbot, API project or repo connection).

The endpoint only marks the project deleted (instant for the user). This module then erases vectors, keyword index,
files, chat logs and rows. If anything fails, the rows stay and the ingest worker retries later.
"""
import logging

from sqlalchemy import delete, select

from app.core.db.database import AsyncSessionLocal
from app.core.db.models import (
    APIKey, ChatLog, Document, GitHubChunk, GitHubCommitEvent, GitHubDocFile, GitHubRepo, HostedBot, Project,
)
from app.core.rag.bm25 import delete_bm25_index
from app.core.rag.vector_store import get_qdrant_client
from app.core.redis_client import get_redis
from app.core.storage.r2 import delete_files

logger = logging.getLogger(__name__)


def namespace_lock(redis, namespace_id: str, **kwargs):
    """Held while a project is being indexed or erased, so the two never overlap."""
    return redis.lock(f"lock:ns:{namespace_id}", timeout=4 * 3600, **kwargs)


async def _purge(project_id: str) -> None:
    async with AsyncSessionLocal() as db:
        project = await db.get(Project, project_id)
        if not project or not project.deleted_at:
            return
        namespace = project.namespace_id
        documents = (await db.execute(
            select(Document.id, Document.storage_path).where(Document.project_id == project_id))).all()

    redis = await get_redis()
    lock = namespace_lock(redis, namespace, blocking_timeout=1)
    if not await lock.acquire():
        return  # still being indexed: the next sweep removes it
    try:
        qdrant = get_qdrant_client()
        if await qdrant.collection_exists(namespace):
            await qdrant.delete_collection(namespace)
        await delete_bm25_index(namespace)
        await delete_files([d.storage_path for d in documents if d.storage_path])
        for doc in documents:
            await redis.delete(f"progress:{doc.id}", f"ingest_payload:{doc.id}")

        repos = select(GitHubRepo.id).where(GitHubRepo.project_id == project_id)
        files = select(GitHubDocFile.id).where(GitHubDocFile.repo_id.in_(repos))
        async with AsyncSessionLocal() as db:
            for statement in (
                delete(GitHubChunk).where(GitHubChunk.doc_file_id.in_(files)),
                delete(GitHubDocFile).where(GitHubDocFile.repo_id.in_(repos)),
                delete(GitHubCommitEvent).where(GitHubCommitEvent.repo_id.in_(repos)),
                delete(GitHubRepo).where(GitHubRepo.project_id == project_id),
                delete(HostedBot).where(HostedBot.project_id == project_id),
                delete(APIKey).where(APIKey.project_id == project_id),
                delete(Document).where(Document.project_id == project_id),
                delete(ChatLog).where(ChatLog.namespace_id == namespace),
                delete(Project).where(Project.id == project_id),
            ):
                await db.execute(statement.execution_options(synchronize_session=False))
            await db.commit()
        await redis.delete(f"rag:ver:{namespace}")
        logger.info(f"Project {project_id} erased")
    finally:
        await lock.release()


async def purge_project(project_id: str) -> None:
    try:
        await _purge(project_id)
    except Exception:
        logger.exception(f"Could not erase project {project_id}; will retry")


async def sweep_deleted_projects(limit: int = 50) -> None:
    async with AsyncSessionLocal() as db:
        ids = (await db.execute(
            select(Project.id).where(Project.deleted_at.is_not(None)).limit(limit))).scalars().all()
    for project_id in ids:
        await purge_project(project_id)