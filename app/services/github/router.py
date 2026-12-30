"""GitHub Ingestion Service: connect repos, sync docs, incremental updates."""
import uuid
import re
from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func

from app.core.db.database import get_db
from app.core.db.models import User, Project, GitHubRepo, GitHubDocFile, GitHubCommitEvent, HostedBot
from app.core.db.schemas import ConnectRepoRequest, GitHubRepoResponse, UpdateRepoSettingsRequest
from app.core.auth.dependencies import get_current_active_user, require_plan
from app.core.rag.vector_store import create_collection, delete_collection
from app.services.github.connector import GitHubConnector, webhook_public_url, is_publicly_reachable
from app.workers.jobs import enqueue_github_initial_ingest
from app.config import PLAN_LIMITS, settings
from app.core.encryption import encrypt_value, decrypt_value

from app.core.github_source import get_owned_github_repo, project_has_api, publish_flags, detach_publishing
from app.core.rag.bm25 import delete_bm25_index


from app.core.github_url import parse_repo_url

from app.core.analytics import usage_totals

from app.core import observability as obs

from app.core.entitlements import require_project_live
from app.core.project_cleanup import purge_project

router = APIRouter()


async def _check_repo_limit(user: User, db: AsyncSession):
    count = await db.scalar(
        select(
            func.count(GitHubRepo.id)
        ).join(Project, GitHubRepo.project_id == Project.id).where(
            Project.user_id == user.id,
            Project.deleted_at.is_(None),
        )
    )
    limit = PLAN_LIMITS[user.plan]["github_repos"]
    if limit != float("inf") and count >= limit:
        raise HTTPException(status_code=403, detail=f"Plan limit reached: max {int(limit)} GitHub repos")


def _webhook_failure_notice(error: Exception) -> str:
    status = getattr(getattr(error, "response", None), "status_code", None)
    if status in (403, 404):
        return (
            "Couldn't create the webhook, so this repository will be checked for new commits about every minute "
            "(polling) instead. For instant updates the token needs permission to manage webhooks (classic token: "
            "'admin:repo_hook' scope; fine-grained token: Repository permissions → Webhooks: Read and write) and you "
            "must be an admin of the repository."
        )
    if status == 422:
        return (
            "GitHub says a webhook for this server already exists on the repository (probably from an earlier "
            "connection). Using polling instead - delete the old webhook under the repository's Settings → Webhooks "
            "if you want instant updates."
        )
    return "Couldn't create the webhook, so this repository will be checked for new commits about every minute (polling) instead."


@router.post("/connect")
async def connect_repo(
    body: ConnectRepoRequest,
    user: User = Depends(require_plan("pro")),
    db: AsyncSession = Depends(get_db),
):
    await _check_repo_limit(user, db)

    parsed = parse_repo_url(body.repo_url)
    if not parsed:
        raise HTTPException(status_code=400, detail="That doesn't look like a GitHub repository link.")
    owner, repo_name = parsed
    repo_url = f"{settings.GITHUB_WEB_URL}/{owner}/{repo_name}"

    already = await db.scalar(
        select(GitHubRepo.id).join(Project, GitHubRepo.project_id == Project.id).where(
            Project.user_id == user.id,
            Project.deleted_at.is_(None),
            func.lower(GitHubRepo.owner) == owner.lower(),
            func.lower(GitHubRepo.repo_name) == repo_name.lower(),
        )
    )
    if already:
        raise HTTPException(status_code=409, detail=f"{owner}/{repo_name} is already connected.")

    # ── Check everything BEFORE creating anything, and explain failures clearly ──
    connector = GitHubConnector(body.github_token)
    with obs.span(
        "github_connect_checks", root=True, project=obs.PROJECT_INGEST, tags=["github", "connect"],
        inputs={"repo": f"{owner}/{repo_name}", "token_kind": connector.token_kind()},
        metadata={"user_id": user.id, "plan": user.plan},
    ) as sp:
        repo_info = await connector.check_repo_access(owner, repo_name)                 # 1) can the token see the repo?
        owner, repo_name = repo_info.get("owner", {}).get("login", owner), repo_info.get("name", repo_name)  # real spelling
        branch = repo_info.get("default_branch") or "main"
        doc_files = await connector.discover_doc_files_checked(owner, repo_name, branch)  # 2) can it read the files?
        sp.output(repo=f"{owner}/{repo_name}", branch=branch, doc_files_found=len(doc_files), sample=doc_files[:10])
        if not doc_files:                                                               # 3) is there documentation?
            raise HTTPException(
                status_code=400,
                detail=(
                    f"No documentation files were found in {owner}/{repo_name} (branch '{branch}'). I look for README / "
                    f"CHANGELOG / CONTRIBUTING / LICENSE files at the top level, and .md, .mdx, .rst or .txt files inside "
                    f"folders named docs, doc, documentation, guides, manual or wiki."
                ),
            )
    head_sha = await connector.get_branch_sha(owner, repo_name, branch)

    # ── Create the project ──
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

    # ── Real-time updates need a webhook GitHub can reach; otherwise fall back to polling ──
    tracking_mode = body.tracking_mode
    notice = None
    webhook_id = None
    webhook_secret_enc = None
    if tracking_mode == "webhook":
        if not is_publicly_reachable(webhook_public_url()):
            tracking_mode = "polling"
            notice = (
                "Webhooks only work when GitHub can reach your server over a public https:// address (set "
                "PUBLIC_API_URL when you deploy). Using polling for now: new commits are picked up about every minute."
            )
        else:
            try:
                import secrets as sec
                webhook_secret = sec.token_hex(32)
                webhook_id = await connector.register_webhook(owner, repo_name, webhook_secret)
                webhook_secret_enc = encrypt_value(webhook_secret)
            except Exception as e:
                tracking_mode = "polling"
                notice = _webhook_failure_notice(e)

    repo = GitHubRepo(
        id=str(uuid.uuid4()),
        project_id=project_id,
        repo_url=repo_url,
        owner=owner,
        repo_name=repo_name,
        default_branch=branch,
        github_token=encrypt_value(body.github_token),
        webhook_id=webhook_id,
        webhook_secret=webhook_secret_enc,
        tracking_mode=tracking_mode,
        last_commit_sha=head_sha,
        notification_webhook_url=body.notification_webhook_url,
    )
    db.add(repo)
    await db.flush()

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
        "tracking_mode": tracking_mode,
        "doc_files_found": len(doc_files),
        "status": "processing",
        "notice": notice,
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
    flags = await publish_flags(db, [r.project_id for r in repos])
    namespaces = {pid: ns for pid, ns in (await db.execute(
        select(Project.id, Project.namespace_id).where(Project.id.in_([r.project_id for r in repos])))).all()} if repos else {}
    usage = await usage_totals(db, list(namespaces.values()))   # tokens used by each repository's project
    out = []
    for r in repos:
        item = GitHubRepoResponse.model_validate(r).model_dump(mode="json")
        item["project_id"] = r.project_id
        item["hosted"] = flags[r.project_id]["hosted"]   # published as a hosted chatbot?
        item["api"] = flags[r.project_id]["api"]         # Plug & Play API enabled?
        item["tokens_month"] = usage.get(namespaces.get(r.project_id), {}).get("tokens_month", 0)
        out.append(item)
    return out

@router.get("/repos/{repo_id}/publish")
async def get_publish_status(
    repo_id: str,
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    """Is this repository published as a hosted chatbot and/or a Plug & Play API?"""
    repo, project = await get_owned_github_repo(db, user, repo_id)
    bot = await db.scalar(select(HostedBot).where(HostedBot.project_id == project.id))
    return {
        "project_id": project.id,
        "hosted": (
            {"bot_id": project.id, "name": bot.name, "public_url": bot.public_url, "is_active": bot.is_active}
            if bot else None
        ),
        "api": {"enabled": await project_has_api(db, project.id)},
    }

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
    await require_project_live(db, user, project)

    github_token = decrypt_value(repo.github_token)
    connector = GitHubConnector(github_token)
    with obs.span(
        "github_resync_checks", root=True, project=obs.PROJECT_INGEST, tags=["github", "resync"],
        inputs={"repo": f"{repo.owner}/{repo.repo_name}", "token_kind": connector.token_kind()},
        metadata={"user_id": user.id, "repo_id": repo.id},
    ) as sp:
        info = await connector.check_repo_access(repo.owner, repo.repo_name)
        branch = info.get("default_branch") or repo.default_branch or "main"
        doc_files = await connector.discover_doc_files_checked(repo.owner, repo.repo_name, branch)
        sp.output(branch=branch, doc_files_found=len(doc_files))

    project.status = "processing"

    await enqueue_github_initial_ingest(
        repo_id=repo.id,
        project_id=repo.project_id,
        namespace_id=project.namespace_id,
        owner=repo.owner,
        repo_name=repo.repo_name,
        doc_files=doc_files,
        github_token=github_token,
        force=True,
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
    await require_project_live(db, user, project)

    if body.poll_interval is not None:
        repo.poll_interval = body.poll_interval
    if body.notification_webhook_url is not None:
        repo.notification_webhook_url = body.notification_webhook_url

    return {"message": "Settings updated"}


@router.delete("/repos/{repo_id}", status_code=204)
async def disconnect_repo(
    repo_id: str,
    background: BackgroundTasks,
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    repo = await db.get(GitHubRepo, repo_id)
    if not repo:
        raise HTTPException(status_code=404, detail="Repo not found")
    project = await db.get(Project, repo.project_id)
    if not project or project.user_id != user.id:
        raise HTTPException(status_code=403, detail="Access denied")

        # Stop GitHub from calling us (best effort)
    if repo.webhook_id:
        try:
            await GitHubConnector(decrypt_value(repo.github_token)).delete_webhook(
                repo.owner, repo.repo_name, repo.webhook_id
            )
        except Exception:
            pass

    # The knowledge source is going away, so the chatbot / API built on it go too
    await detach_publishing(db, project.id)
    project.deleted_at = datetime.now(timezone.utc)
    await db.commit()  # offline at once; the data is erased right after the response
    background.add_task(purge_project, project.id)
