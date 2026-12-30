"""
Background ingest worker — run alongside the API server.
Polls the BullMQ Redis queue and processes ingest jobs.

Usage:
    python -m app.workers.ingest_worker
"""
import asyncio
import json
import logging
import signal
from datetime import datetime, timezone

from app.core.db.database import AsyncSessionLocal
from app.core.db.models import Document, Project, GitHubRepo
from app.core.redis_client import get_redis
from app.core.rag.ingestion import ingest_document
from app.core.storage.r2 import download_file

from app.config import settings

from app.core.cleanup import sweep_expired_instant_sessions

from app.core import observability as obs

from app.workers.jobs import INGEST_QUEUE, GITHUB_QUEUE, CLEANUP_QUEUE

from app.core.project_cleanup import namespace_lock, sweep_deleted_projects
from app.core.rag.bm25 import rebuild_bm25_from_qdrant

MAX_JOB_ATTEMPTS = 3

SWEEP_INTERVAL_SECONDS = settings.INSTANT_SWEEP_INTERVAL_SECONDS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ingest_worker")

POLL_INTERVAL = settings.INGEST_POLL_INTERVAL_SECONDS
running = True


async def _wait_for_document(db, document_id: str, attempts: int = 30, delay: float = 0.5):
    """The upload request commits its Document row a moment after queueing the job: wait up to ~15s for it
    instead of silently dropping the job."""
    for _ in range(attempts):
        doc = await db.get(Document, document_id)
        if doc:
            return doc
        await asyncio.sleep(delay)
    return None

async def process_ingest_job(job_data: dict):
    document_id = job_data["document_id"]
    namespace_id = job_data["namespace_id"]
    project_id = job_data["project_id"]
    filename = job_data["filename"]
    mime_type = job_data["mime_type"]
    storage_path = job_data["storage_path"]

    logger.info(f"Processing ingest job: {document_id} ({filename})")

    async with AsyncSessionLocal() as db:
        doc = await _wait_for_document(db, document_id)
        if not doc:
            logger.error(f"Document {document_id} never appeared in the database (waited 15s) — job dropped")
            return

        try:
            with obs.span(
                "ingest_job", root=True, project=obs.PROJECT_INGEST, tags=["ingest", "upload"],
                inputs={"filename": filename, "mime_type": mime_type},
                metadata={
                    "document_id": document_id, "project_id": project_id,
                    "namespace_id": namespace_id, "file_size": doc.file_size,
                },
            ) as sp:
                doc.status = "processing"
                await db.commit()

                # Try to get file bytes from Redis temp store first
                redis = await get_redis()

                # IMPORTANT:
                # Use a completely separate Redis client for binary document payloads.
                # Do NOT reuse the connection pool from the normal decode_responses=True client.
                raw_redis = redis.__class__.from_url(
                    settings.REDIS_URL,
                    decode_responses=False,
                )

                file_bytes = await raw_redis.get(f"ingest_payload:{document_id}")

                if file_bytes:
                    await raw_redis.delete(f"ingest_payload:{document_id}")
                    sp.meta(payload_source="redis")
                else:
                    # Fall back to R2 download
                    file_bytes = await download_file(storage_path)
                    sp.meta(payload_source="r2")

                await raw_redis.close()

                chunk_count = await ingest_document(
                    file_bytes=file_bytes,
                    filename=filename,
                    mime_type=mime_type,
                    document_id=document_id,
                    namespace_id=namespace_id,
                    project_id=project_id,
                )

                async with AsyncSessionLocal() as db2:
                    doc2 = await db2.get(Document, document_id)
                    if doc2:
                        doc2.status = "done"
                        doc2.chunk_count = chunk_count
                    project2 = await db2.get(Project, project_id)
                    if project2 and project2.status in ("processing", "pending"):
                        project2.status = "ready"
                    await db2.commit()

                sp.output(chunk_count=chunk_count)

            logger.info(f"Ingest done: {document_id} — {chunk_count} chunks")

        except Exception as e:
            logger.error(f"Ingest failed for {document_id}: {e}", exc_info=True)
            async with AsyncSessionLocal() as db2:
                doc2 = await db2.get(Document, document_id)
                if doc2:
                    doc2.status = "failed"
                    doc2.error_message = str(e)[:500]
                await db2.commit()


async def consume(queue: str, handler) -> None:
    """
    A job stays in the "active" list until it finishes, so a crash or restart doesn't lose it.
    Only one job per project runs at a time.
    """
    redis = await get_redis()
    waiting, active = f"bull:{queue}:wait", f"bull:{queue}:active"
    while running:
        try:
            raw = await redis.blmove(waiting, active, POLL_INTERVAL, "LEFT", "RIGHT")
            if not raw:
                continue
            job = json.loads(raw)
            if await redis.hincrby("jobs:attempts", job["id"], 1) <= MAX_JOB_ATTEMPTS:
                async with namespace_lock(redis, job["data"]["namespace_id"]):
                    await handler(job)
            else:
                logger.error(f"Giving up on {queue} job {job['id']} after {MAX_JOB_ATTEMPTS} attempts")
            await redis.lrem(active, 1, raw)
            await redis.hdel("jobs:attempts", job["id"])
        except Exception as e:
            logger.error(f"{queue} worker error: {e}", exc_info=True)
            await asyncio.sleep(2)


async def recover_interrupted_jobs() -> None:
    """Run once at start-up (run a single ingest-worker container)."""
    redis = await get_redis()
    async for key in redis.scan_iter(match="lock:ns:*"):
        await redis.delete(key)
    for queue in (INGEST_QUEUE, GITHUB_QUEUE):
        while await redis.lmove(f"bull:{queue}:active", f"bull:{queue}:wait", "RIGHT", "LEFT"):
            logger.warning(f"Re-queued an interrupted {queue} job")


async def _project_is_gone(project_id: str) -> bool:
    async with AsyncSessionLocal() as db:
        project = await db.get(Project, project_id)
        return bool(project and project.deleted_at)


async def process_upload_job(job: dict):
    data = job.get("data", {})
    if not await _project_is_gone(data["project_id"]):
        await process_ingest_job(data)

async def process_github_job(job: dict):
    job_name = job.get("name")
    data = job.get("data", {})
    async with AsyncSessionLocal() as db:  # a job queued before the plan changed must not run
        repo = await db.get(GitHubRepo, data.get("repo_id"))
    if not repo or not repo.sync_active or await _project_is_gone(repo.project_id):
        return

    if job_name == "github_initial_ingest":
        await _github_initial_ingest(data)
    elif job_name == "github_incremental_ingest":
        await _github_incremental_ingest(data)

@obs.traced("github_remove_file")
async def _remove_github_file(namespace_id: str, repo_id: str, file_path: str) -> None:
    """A doc file no longer exists in the repo: remove it from the search index and from our records."""
    from sqlalchemy import delete
    from app.core.db.models import GitHubDocFile
    from app.core.rag.vector_store import delete_points_by_source

    await delete_points_by_source(namespace_id, file_path)
    async with AsyncSessionLocal() as db:
        await db.execute(delete(GitHubDocFile).where(GitHubDocFile.repo_id == repo_id, GitHubDocFile.file_path == file_path))
        await db.commit()

@obs.traced("github_sync_file")
async def _sync_github_file(
    connector, *, repo_id: str, namespace_id: str, project_id: str, owner: str, repo_name: str,
    file_path: str, ref: str | None = None, force: bool = False,
) -> str:
    """
    Bring ONE doc file up to date in the index. Returns 'indexed', 'unchanged' or 'removed'.
    The new version is indexed first and the old vectors are removed afterwards, so the chatbot keeps answering
    during an update and never shows duplicated or outdated passages.
    """
    import uuid
    from fastapi import HTTPException
    from sqlalchemy import select
    from app.core.db.models import GitHubDocFile
    from app.core.rag.ingestion import ingest_document
    from app.core.rag.vector_store import delete_stale_points

    async with AsyncSessionLocal() as db:
        row = await db.scalar(select(GitHubDocFile).where(
            GitHubDocFile.repo_id == repo_id, GitHubDocFile.file_path == file_path))

    try:
        content_str, sha = await connector.get_file_content(owner, repo_name, file_path, ref=ref)
    except HTTPException as e:
        if e.status_code != 404:
            raise
        # 404 can mean "file deleted" OR "repo/token no longer reachable". Only remove when the repo is reachable.
        await connector.get_repo(owner, repo_name)   # raises if the repo itself is the problem -> nothing is removed
        await _remove_github_file(namespace_id, repo_id, file_path)
        return "removed"

    if not content_str.strip():
        return "unchanged"
    if row and row.current_sha == sha and not force:
        return "unchanged"

    ext = "." + file_path.rsplit(".", 1)[-1].lower()
    mime = "text/markdown" if ext in (".md", ".mdx") else "text/plain"
    document_id = str(uuid.uuid4())

    chunk_count = await ingest_document(
        file_bytes=content_str.encode("utf-8"),
        filename=file_path,
        mime_type=mime,
        document_id=document_id,
        namespace_id=namespace_id,
        project_id=project_id,
    )
    await delete_stale_points(namespace_id, file_path, keep_document_id=document_id)

    async with AsyncSessionLocal() as db:
        existing = await db.scalar(select(GitHubDocFile).where(
            GitHubDocFile.repo_id == repo_id, GitHubDocFile.file_path == file_path))
        if existing:
            existing.current_sha = sha
            existing.chunk_count = chunk_count
            existing.last_indexed_at = datetime.now(timezone.utc)
        else:
            db.add(GitHubDocFile(
                id=str(uuid.uuid4()), repo_id=repo_id, file_path=file_path, current_sha=sha, chunk_count=chunk_count,
            ))
        await db.commit()
    return "indexed"

@obs.traced("github_initial_ingest", root=True, project=obs.PROJECT_INGEST, tags=["github", "sync"])
async def _github_initial_ingest(data: dict):
    """Full sync: index new/changed docs, skip unchanged ones, and drop docs that no longer exist in the repo."""
    from sqlalchemy import select
    from app.services.github.connector import GitHubConnector
    from app.core.db.models import GitHubDocFile

    repo_id = data["repo_id"]
    namespace_id = data["namespace_id"]
    project_id = data["project_id"]
    owner = data["owner"]
    repo_name = data["repo_name"]
    doc_files = data["doc_files"]
    force = bool(data.get("force", False))   # "Force full re-sync" re-indexes even unchanged files

    connector = GitHubConnector(data["github_token"])
    stats = {"indexed": 0, "unchanged": 0, "removed": 0, "failed": 0}

    async with AsyncSessionLocal() as db:
        known = {r.file_path for r in (await db.execute(
            select(GitHubDocFile).where(GitHubDocFile.repo_id == repo_id))).scalars().all()}
    for file_path in known - set(doc_files):
        try:
            await _remove_github_file(namespace_id, repo_id, file_path)
            stats["removed"] += 1
        except Exception as e:
            logger.error(f"Failed to remove {file_path}: {e}")

    for file_path in doc_files:
        try:
            result = await _sync_github_file(
                connector, repo_id=repo_id, namespace_id=namespace_id, project_id=project_id,
                owner=owner, repo_name=repo_name, file_path=file_path, force=force,
            )
            stats[result] += 1
        except Exception as e:
            stats["failed"] += 1
            logger.error(f"Failed to index {file_path}: {e}")
    if stats["indexed"] or stats["removed"]:
        await rebuild_bm25_from_qdrant(namespace_id)

    logger.info(f"GitHub sync {owner}/{repo_name}: {stats}")

    # Only call it failed when files existed and NONE of them could be indexed
    nothing_worked = stats["failed"] > 0 and (stats["indexed"] + stats["unchanged"]) == 0
    obs.annotate(sync_stats=stats, nothing_worked=nothing_worked)
    async with AsyncSessionLocal() as db:
        project = await db.get(Project, project_id)
        if project:
            project.status = "failed" if nothing_worked else "ready"
        await db.commit()

@obs.traced("github_incremental_ingest", root=True, project=obs.PROJECT_INGEST, tags=["github", "push"])
async def _github_incremental_ingest(data: dict):
    """A push happened: update only the changed doc files (a file that was deleted is removed from the index)."""
    from app.services.github.connector import GitHubConnector

    connector = GitHubConnector(data["github_token"])
    for file_path in data["changed_doc_files"]:
        try:
            await _sync_github_file(
                connector, repo_id=data["repo_id"], namespace_id=data["namespace_id"], project_id=data["project_id"],
                owner=data["owner"], repo_name=data["repo_name"], file_path=file_path, ref=data["commit_sha"],
            )
        except Exception as e:
            logger.error(f"Incremental ingest failed for {file_path}: {e}")
    await rebuild_bm25_from_qdrant(data["namespace_id"])


async def run_cleanup_worker():
    redis = await get_redis()
    logger.info("Cleanup worker started.")

    while running:
        try:
            job_raw = await redis.blpop(f"bull:{CLEANUP_QUEUE}:wait", timeout=POLL_INTERVAL)
            if job_raw:
                _, job_json = job_raw
                job = json.loads(job_json)
                data = job.get("data", {})
                namespace_id = data.get("namespace_id")
                storage_paths = data.get("storage_paths", [])
                project_id = data.get("project_id")

                if namespace_id:
                    from app.core.rag.vector_store import delete_collection
                    from app.core.rag.bm25 import delete_bm25_index
                    await delete_collection(namespace_id)
                    await delete_bm25_index(namespace_id)

                if storage_paths:
                    from app.core.storage.r2 import delete_files
                    await delete_files(storage_paths)

                if project_id:
                    async with AsyncSessionLocal() as db:
                        project = await db.get(Project, project_id)
                        if project:
                            project.deleted_at = datetime.now(timezone.utc)
                        await db.commit()
        except Exception as e:
            logger.error(f"Cleanup worker error: {e}")
            await asyncio.sleep(2)


async def run_instant_sweeper():
    """Periodically purge expired Instant Chat sessions (vectors, files, chat logs, DB rows)."""
    logger.info("Instant-session sweeper started.")
    await asyncio.sleep(30)  # let the rest of the stack finish starting
    while running:
        try:
            await sweep_deleted_projects()  # retry any erase that did not finish
            purged = await sweep_expired_instant_sessions()
            if purged:
                logger.info(f"Instant cleanup: purged {purged} expired session(s)")
        except Exception as e:
            logger.error(f"Instant sweeper error: {e}", exc_info=True)
        for _ in range(SWEEP_INTERVAL_SECONDS):
            if not running:
                break
            await asyncio.sleep(1)

def handle_signal(sig, frame):
    global running
    logger.info("Shutdown signal received")
    running = False


if __name__ == "__main__":
    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    async def main():
        try:
            await recover_interrupted_jobs()
            await asyncio.gather(
                *(consume(INGEST_QUEUE, process_upload_job) for _ in range(settings.INGEST_CONCURRENCY)),
                *(consume(GITHUB_QUEUE, process_github_job) for _ in range(settings.INGEST_CONCURRENCY)),
                run_cleanup_worker(),
                run_instant_sweeper(),
            )
        finally:
            obs.flush()
    

    asyncio.run(main())
