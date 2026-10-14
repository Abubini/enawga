"""Cleanup helpers: remove a document's data everywhere it lives, and purge expired Instant Chat sessions."""
import logging
from datetime import datetime, timedelta, timezone

from sqlalchemy import delete, select

from app.core.db.database import AsyncSessionLocal
from app.core.db.models import ChatLog, Document, Project
from app.core.redis_client import get_redis
from app.core.rag.vector_store import delete_collection, delete_document_points
from app.core.rag.bm25 import delete_bm25_index, rebuild_bm25_from_qdrant
from app.core.storage.r2 import delete_files

logger = logging.getLogger(__name__)

INSTANT_GRACE = timedelta(minutes=15)   # never touch very young sessions
SWEEP_BATCH = 100                       # max sessions purged per sweep
SWEEP_LOCK_KEY = "cleanup:instant_sweep_lock"


async def delete_document_data(namespace_id: str, document_id: str, storage_path: str | None = None) -> None:
    """Delete one document's vectors, keyword-index entries and stored file (the DB row is the caller's job)."""
    await delete_document_points(namespace_id, document_id)   # vectors (also invalidates cached answers)
    await rebuild_bm25_from_qdrant(namespace_id)               # keyword index without this document

    redis = await get_redis()
    await redis.delete(f"progress:{document_id}", f"ingest_payload:{document_id}")

    if storage_path:
        try:
            await delete_files([storage_path])
        except Exception as e:
            logger.warning(f"Could not delete stored file {storage_path}: {e}")


async def purge_instant_project(project_id: str, namespace_id: str) -> None:
    """
    Remove EVERYTHING an Instant Chat session left behind: vectors, keyword index, uploaded files,
    chat logs and database rows. External data goes first; the DB rows go last, so if anything fails
    the project is still found (and retried) by the next sweep.
    """
    async with AsyncSessionLocal() as db:
        docs = (await db.execute(
            select(Document.id, Document.storage_path).where(Document.project_id == project_id)
        )).all()
    doc_ids = [d.id for d in docs]
    storage_paths = [d.storage_path for d in docs]

    await delete_collection(namespace_id)
    await delete_bm25_index(namespace_id)
    if storage_paths:
        await delete_files(storage_paths)   # raises on failure -> DB rows stay -> retried next sweep

    redis = await get_redis()
    keys = [f"rag:ver:{namespace_id}"]
    for doc_id in doc_ids:
        keys += [f"progress:{doc_id}", f"ingest_payload:{doc_id}"]
    await redis.delete(*keys)

    async with AsyncSessionLocal() as db:
        await db.execute(delete(ChatLog).where(ChatLog.namespace_id == namespace_id))
        await db.execute(delete(Document).where(Document.project_id == project_id))
        await db.execute(delete(Project).where(Project.id == project_id))
        await db.commit()


async def sweep_expired_instant_sessions() -> int:
    """Purge Instant Chat projects whose Redis session has expired or been deleted. Returns how many."""
    redis = await get_redis()
    # Only one worker sweeps at a time (safe when you run several worker containers)
    if not await redis.set(SWEEP_LOCK_KEY, "1", nx=True, ex=300):
        return 0

    cutoff = datetime.now(timezone.utc) - INSTANT_GRACE
    async with AsyncSessionLocal() as db:
        candidates = (await db.execute(
            select(Project.id, Project.namespace_id)
            .where(Project.type == "instant", Project.created_at < cutoff)
            .order_by(Project.created_at)
            .limit(1000)
        )).all()

    purged = 0
    for project_id, namespace_id in candidates:
        if purged >= SWEEP_BATCH:
            break
        session_id = namespace_id.removeprefix("instant-")
        if await redis.exists(f"session:{session_id}"):
            continue  # session is still alive (the user is chatting or may come back)
        try:
            await purge_instant_project(project_id, namespace_id)
            purged += 1
        except Exception:
            logger.exception(f"Could not purge instant session {namespace_id}; will retry on the next sweep")
    return purged