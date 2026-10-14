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
from app.core.db.models import Document, Project
from app.core.redis_client import get_redis
from app.core.rag.ingestion import ingest_document
from app.core.storage.r2 import download_file

from app.config import settings

from app.core.cleanup import sweep_expired_instant_sessions

SWEEP_INTERVAL_SECONDS = 600

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ingest_worker")

INGEST_QUEUE = "ingest"
POLL_INTERVAL = 1.0
running = True


async def process_ingest_job(job_data: dict):
    document_id = job_data["document_id"]
    namespace_id = job_data["namespace_id"]
    project_id = job_data["project_id"]
    filename = job_data["filename"]
    mime_type = job_data["mime_type"]
    storage_path = job_data["storage_path"]

    logger.info(f"Processing ingest job: {document_id} ({filename})")

    async with AsyncSessionLocal() as db:
        doc = await db.get(Document, document_id)
        if not doc:
            logger.warning(f"Document {document_id} not found — skipping")
            return

        try:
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
            else:
                # Fall back to R2 download
                file_bytes = await download_file(storage_path)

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

            logger.info(f"Ingest done: {document_id} — {chunk_count} chunks")

        except Exception as e:
            logger.error(f"Ingest failed for {document_id}: {e}", exc_info=True)
            async with AsyncSessionLocal() as db2:
                doc2 = await db2.get(Document, document_id)
                if doc2:
                    doc2.status = "failed"
                    doc2.error_message = str(e)[:500]
                await db2.commit()


async def run_ingest_worker():
    redis = await get_redis()
    logger.info("Ingest worker started. Polling queue...")

    while running:
        try:
            job_raw = await redis.blpop(f"bull:{INGEST_QUEUE}:wait", timeout=POLL_INTERVAL)
            if job_raw:
                _, job_json = job_raw
                job = json.loads(job_json)
                await process_ingest_job(job.get("data", {}))
        except Exception as e:
            logger.error(f"Worker loop error: {e}", exc_info=True)
            await asyncio.sleep(2)


async def run_github_worker():
    """GitHub ingest worker for the github queue."""
    redis = await get_redis()
    logger.info("GitHub ingest worker started.")

    while running:
        try:
            job_raw = await redis.blpop("bull:github:wait", timeout=POLL_INTERVAL)
            if job_raw:
                _, job_json = job_raw
                job = json.loads(job_json)
                await process_github_job(job)
        except Exception as e:
            logger.error(f"GitHub worker loop error: {e}", exc_info=True)
            await asyncio.sleep(2)


async def process_github_job(job: dict):
    job_name = job.get("name")
    data = job.get("data", {})

    if job_name == "github_initial_ingest":
        await _github_initial_ingest(data)
    elif job_name == "github_incremental_ingest":
        await _github_incremental_ingest(data)


async def _github_initial_ingest(data: dict):
    from app.services.github.connector import GitHubConnector
    from app.core.rag.ingestion import ingest_document
    from app.core.db.models import GitHubDocFile, GitHubChunk
    import uuid

    repo_id = data["repo_id"]
    namespace_id = data["namespace_id"]
    project_id = data["project_id"]
    owner = data["owner"]
    repo_name = data["repo_name"]
    doc_files = data["doc_files"]
    github_token = data["github_token"]

    connector = GitHubConnector(github_token)

    for file_path in doc_files:
        try:
            content_str, sha = await connector.get_file_content(owner, repo_name, file_path)
            content_bytes = content_str.encode("utf-8")
            ext = "." + file_path.rsplit(".", 1)[-1].lower()
            mime = "text/markdown" if ext in (".md", ".mdx") else "text/plain"
            doc_id = str(uuid.uuid4())

            chunk_count = await ingest_document(
                file_bytes=content_bytes,
                filename=file_path,
                mime_type=mime,
                document_id=doc_id,
                namespace_id=namespace_id,
                project_id=project_id,
            )

            async with AsyncSessionLocal() as db:
                existing = await db.scalar(
                    __import__("sqlalchemy", fromlist=["select"]).select(GitHubDocFile).where(
                        GitHubDocFile.repo_id == repo_id,
                        GitHubDocFile.file_path == file_path,
                    )
                )
                if existing:
                    existing.current_sha = sha
                    existing.chunk_count = chunk_count
                    existing.last_indexed_at = datetime.now(timezone.utc)
                else:
                    doc_file = GitHubDocFile(
                        id=str(uuid.uuid4()),
                        repo_id=repo_id,
                        file_path=file_path,
                        current_sha=sha,
                        chunk_count=chunk_count,
                    )
                    db.add(doc_file)
                await db.commit()
            logger.info(f"GitHub indexed: {file_path} ({chunk_count} chunks)")
        except Exception as e:
            logger.error(f"Failed to index {file_path}: {e}")

    # Mark project as ready
    async with AsyncSessionLocal() as db:
        project = await db.get(Project, project_id)
        if project:
            project.status = "ready"
        await db.commit()


async def _github_incremental_ingest(data: dict):
    from app.services.github.connector import GitHubConnector
    from app.core.rag.ingestion import ingest_document
    from app.core.db.models import GitHubDocFile
    from sqlalchemy import select

    repo_id = data["repo_id"]
    namespace_id = data["namespace_id"]
    project_id = data["project_id"]
    owner = data["owner"]
    repo_name = data["repo_name"]
    changed_files = data["changed_doc_files"]
    commit_sha = data["commit_sha"]
    github_token = data["github_token"]

    connector = GitHubConnector(github_token)

    for file_path in changed_files:
        try:
            content_str, sha = await connector.get_file_content(owner, repo_name, file_path, ref=commit_sha)
            content_bytes = content_str.encode("utf-8")
            ext = "." + file_path.rsplit(".", 1)[-1].lower()
            mime = "text/markdown" if ext in (".md", ".mdx") else "text/plain"
            import uuid
            doc_id = str(uuid.uuid4())

            chunk_count = await ingest_document(
                file_bytes=content_bytes,
                filename=file_path,
                mime_type=mime,
                document_id=doc_id,
                namespace_id=namespace_id,
                project_id=project_id,
            )

            async with AsyncSessionLocal() as db:
                existing = await db.scalar(
                    select(GitHubDocFile).where(
                        GitHubDocFile.repo_id == repo_id,
                        GitHubDocFile.file_path == file_path,
                    )
                )
                if existing:
                    existing.current_sha = sha
                    existing.chunk_count = chunk_count
                    existing.last_indexed_at = datetime.now(timezone.utc)
                else:
                    new_doc = GitHubDocFile(
                        id=str(uuid.uuid4()),
                        repo_id=repo_id,
                        file_path=file_path,
                        current_sha=sha,
                        chunk_count=chunk_count,
                    )
                    db.add(new_doc)
                await db.commit()
        except Exception as e:
            logger.error(f"Incremental ingest failed for {file_path}: {e}")


async def run_cleanup_worker():
    redis = await get_redis()
    logger.info("Cleanup worker started.")

    while running:
        try:
            job_raw = await redis.blpop("bull:cleanup:wait", timeout=POLL_INTERVAL)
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
        await asyncio.gather(
            run_ingest_worker(),
            run_github_worker(),
            run_cleanup_worker(),
            run_instant_sweeper(),
        )

    asyncio.run(main())
