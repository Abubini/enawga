"""GitHub Ingestion Service: connect repos, sync docs, incremental updates."""
import uuid
import re
from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.core.db.database import get_db
from app.core.db.models import User, Project, GitHubRepo, GitHubDocFile, GitHubCommitEvent
from app.core.db.schemas import ConnectRepoRequest, GitHubRepoResponse, UpdateRepoSettingsRequest
from app.core.auth.dependencies import get_current_active_user, require_plan
from app.core.rag.vector_store import create_collection, delete_collection
from app.services.github.connector import GitHubConnector
from app.workers.jobs import enqueue_github_initial_ingest
from app.config import PLAN_LIMITS
from app.core.encryption import encrypt_value, decrypt_value

router = APIRouter()


async def _check_repo_limit(user: User, db: AsyncSession):
    count = await db.scalar(
        select(
            __import__("sqlalchemy", fromlist=["func"]).func.count(GitHubRepo.id)
        ).join(Project, GitHubRepo.project_id == Project.id).where(
            Project.user_id == user.id,
            Project.deleted_at.is_(None),
        )
    )
    limit = PLAN_LIMITS[user.plan]["github_repos"]
    if limit != float("inf") and count >= limit:
        raise HTTPException(status_code=403, detail=f"Plan limit reached: max {int(limit)} GitHub repos")


@router.post("/connect")
async def connect_repo(
    body: ConnectRepoRequest,
    user: User = Depends(require_plan("pro")),
    db: AsyncSession = Depends(get_db),
):
    await _check_repo_limit(user, db)

    connector = GitHubConnector(body.github_token)
    # Validate token and extract owner/repo
    match = re.match(r"https://github\.com/([\w\-\.]+)/([\w\-\.]+)", body.repo_url)
    if not match:
        raise HTTPException(status_code=400, detail="Invalid GitHub repo URL")
    owner, repo_name = match.group(1), match.group(2)

    await connector.validate_token()

    project_id = str(uuid.uuid4())
    namespace_id = f"github-{project_id}"

    project = Project(
        id=project_id,
        user_id=user.id,
        name=f"{owner}/{repo_name}",
        type="github",
        namespace_id=namespace_id,
        status="processing",
    )
    db.add(project)
    await db.flush()

    await create_collection(namespace_id)

    # Register webhook if applicable
    webhook_id = None
    webhook_secret_enc = None
    if body.tracking_mode == "webhook":
        try:
            import secrets as sec
            webhook_secret = sec.token_hex(32)
            webhook_id = await connector.register_webhook(
                owner, repo_name, webhook_secret
            )
            webhook_secret_enc = encrypt_value(webhook_secret)
        except Exception:
            # Fall back to polling if webhook fails
            body.tracking_mode = "polling"

    repo = GitHubRepo(
        id=str(uuid.uuid4()),
        project_id=project_id,
        repo_url=body.repo_url,
        owner=owner,
        repo_name=repo_name,
        github_token=encrypt_value(body.github_token),
        webhook_id=webhook_id,
        webhook_secret=webhook_secret_enc,
        tracking_mode=body.tracking_mode,
        notification_webhook_url=body.notification_webhook_url,
    )
    db.add(repo)
    await db.flush()

    # Discover and enqueue initial ingestion
    doc_files = await connector.discover_doc_files(owner, repo_name)
    await enqueue_github_initial_ingest(
        repo_id=repo.id,
        project_id=project_id,
        namespace_id=namespace_id,
        owner=owner,
        repo_name=repo_name,
        doc_files=doc_files,
        github_token=body.github_token,
    )

    return {
        "repo_id": repo.id,
        "project_id": project_id,
        "tracking_mode": body.tracking_mode,
        "doc_files_found": len(doc_files),
        "status": "processing",
    }


@router.get("/repos")
async def list_repos(
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(GitHubRepo).join(Project, GitHubRepo.project_id == Project.id).where(
            Project.user_id == user.id,
            Project.deleted_at.is_(None),
        )
    )
    repos = result.scalars().all()
    return [GitHubRepoResponse.model_validate(r) for r in repos]


@router.get("/repos/{repo_id}/status")
async def get_repo_status(
    repo_id: str,
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    repo = await db.get(GitHubRepo, repo_id)
    if not repo:
        raise HTTPException(status_code=404, detail="Repo not found")
    project = await db.get(Project, repo.project_id)
    if not project or project.user_id != user.id:
        raise HTTPException(status_code=403, detail="Access denied")

    doc_files_result = await db.execute(
        select(GitHubDocFile).where(GitHubDocFile.repo_id == repo_id)
    )
    doc_files = doc_files_result.scalars().all()

    return {
        "repo_id": repo_id,
        "status": project.status,
        "tracking_mode": repo.tracking_mode,
        "last_commit_sha": repo.last_commit_sha,
        "doc_files": [
            {"path": f.file_path, "chunk_count": f.chunk_count, "last_indexed_at": f.last_indexed_at}
            for f in doc_files
        ],
    }


@router.post("/repos/{repo_id}/resync")
async def resync_repo(
    repo_id: str,
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    repo = await db.get(GitHubRepo, repo_id)
    if not repo:
        raise HTTPException(status_code=404, detail="Repo not found")
    project = await db.get(Project, repo.project_id)
    if not project or project.user_id != user.id:
        raise HTTPException(status_code=403, detail="Access denied")

    github_token = decrypt_value(repo.github_token)
    connector = GitHubConnector(github_token)
    doc_files = await connector.discover_doc_files(repo.owner, repo.repo_name)

    project.status = "processing"

    await enqueue_github_initial_ingest(
        repo_id=repo.id,
        project_id=repo.project_id,
        namespace_id=project.namespace_id,
        owner=repo.owner,
        repo_name=repo.repo_name,
        doc_files=doc_files,
        github_token=github_token,
    )
    return {"message": "Re-sync started", "doc_files_found": len(doc_files)}


@router.put("/repos/{repo_id}/settings")
async def update_repo_settings(
    repo_id: str,
    body: UpdateRepoSettingsRequest,
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    repo = await db.get(GitHubRepo, repo_id)
    if not repo:
        raise HTTPException(status_code=404, detail="Repo not found")
    project = await db.get(Project, repo.project_id)
    if not project or project.user_id != user.id:
        raise HTTPException(status_code=403, detail="Access denied")

    if body.poll_interval is not None:
        repo.poll_interval = body.poll_interval
    if body.notification_webhook_url is not None:
        repo.notification_webhook_url = body.notification_webhook_url

    return {"message": "Settings updated"}


@router.delete("/repos/{repo_id}", status_code=204)
async def disconnect_repo(
    repo_id: str,
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    repo = await db.get(GitHubRepo, repo_id)
    if not repo:
        raise HTTPException(status_code=404, detail="Repo not found")
    project = await db.get(Project, repo.project_id)
    if not project or project.user_id != user.id:
        raise HTTPException(status_code=403, detail="Access denied")

    await delete_collection(project.namespace_id)
    project.deleted_at = datetime.now(timezone.utc)
