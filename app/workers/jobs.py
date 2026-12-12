"""BullMQ job enqueueing helpers — wraps Redis-based queue."""
import json
import uuid
from datetime import datetime, timezone
from app.core.redis_client import get_redis
from app.config import settings

INGEST_QUEUE = "ingest"
GITHUB_QUEUE = "github"
CLEANUP_QUEUE = "cleanup"
BILLING_QUEUE = "billing"


async def _enqueue(queue_name: str, job_name: str, data: dict, opts: dict | None = None) -> str:
    """Push a job onto a BullMQ-compatible Redis queue."""
    redis = await get_redis()
    job_id = str(uuid.uuid4())
    job_payload = json.dumps({
        "id": job_id,
        "name": job_name,
        "data": data,
        "opts": opts or {},
        "timestamp": int(datetime.now(timezone.utc).timestamp() * 1000),
    })
    await redis.rpush(f"bull:{queue_name}:wait", job_payload)
    return job_id


async def enqueue_ingest(
    document_id: str,
    namespace_id: str,
    storage_path: str,
    project_id: str,
    user_id: str,
    file_bytes: bytes,
    filename: str,
    mime_type: str,
) -> str:
    # Store file bytes in Redis temporarily for worker pickup
    redis = await get_redis()
    await redis.set(f"ingest_payload:{document_id}", file_bytes, ex=settings.INGEST_PAYLOAD_TTL_SECONDS)

    return await _enqueue(INGEST_QUEUE, "ingest_document", {
        "document_id": document_id,
        "namespace_id": namespace_id,
        "storage_path": storage_path,
        "project_id": project_id,
        "user_id": user_id,
        "filename": filename,
        "mime_type": mime_type,
    }, opts={"attempts": 3, "backoff": {"type": "exponential", "delay": 2000}})


async def enqueue_github_initial_ingest(
    repo_id: str,
    project_id: str,
    namespace_id: str,
    owner: str,
    repo_name: str,
    doc_files: list[str],
    github_token: str,
    force: bool = False,
) -> str:
    return await _enqueue(GITHUB_QUEUE, "github_initial_ingest", {
        "repo_id": repo_id,
        "project_id": project_id,
        "namespace_id": namespace_id,
        "owner": owner,
        "repo_name": repo_name,
        "doc_files": doc_files,
        "github_token": github_token,
        "force": force,
    }, opts={"attempts": 3, "backoff": {"type": "exponential", "delay": 5000}})


async def enqueue_github_incremental_ingest(
    repo_id: str,
    project_id: str,
    namespace_id: str,
    owner: str,
    repo_name: str,
    changed_doc_files: list[str],
    commit_sha: str,
    github_token: str,
) -> str:
    return await _enqueue(GITHUB_QUEUE, "github_incremental_ingest", {
        "repo_id": repo_id,
        "project_id": project_id,
        "namespace_id": namespace_id,
        "owner": owner,
        "repo_name": repo_name,
        "changed_doc_files": changed_doc_files,
        "commit_sha": commit_sha,
        "github_token": github_token,
    })


async def enqueue_cleanup(
    session_id: str,
    namespace_id: str,
    project_id: str,
    storage_paths: list[str],
) -> str:
    return await _enqueue(CLEANUP_QUEUE, "cleanup_session", {
        "session_id": session_id,
        "namespace_id": namespace_id,
        "project_id": project_id,
        "storage_paths": storage_paths,
    })


async def enqueue_renewal_check() -> str:
    return await _enqueue(BILLING_QUEUE, "check_renewals", {
        "triggered_at": datetime.now(timezone.utc).isoformat(),
    })
