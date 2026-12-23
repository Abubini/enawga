"""
GitHub polling worker — polls repos configured with tracking_mode='polling'.
Detects new commits and triggers incremental ingestion.

Run alongside API:
    python -m app.workers.polling_worker
"""
import asyncio
import logging
from datetime import datetime, timezone

from app.core.db.database import AsyncSessionLocal
from app.core.db.models import GitHubRepo, Project
from app.core.encryption import decrypt_value
from app.services.github.connector import GitHubConnector, is_doc_path, GITHUB_API

from sqlalchemy import or_, select
from app.workers.jobs import enqueue_github_incremental_ingest, enqueue_github_initial_ingest
from app.config import settings


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("polling_worker")

POLL_CHECK_INTERVAL = settings.GITHUB_POLL_INTERVAL_SECONDS  # seconds between scans


async def poll_repos():
    async with AsyncSessionLocal() as db:
        result = await db.execute(
            select(GitHubRepo)
            .join(Project, GitHubRepo.project_id == Project.id)
            .where(
                GitHubRepo.sync_active.is_(True), Project.deleted_at.is_(None),
                or_(GitHubRepo.tracking_mode == "polling", GitHubRepo.needs_sync.is_(True)),
            )
        )
        repos = result.scalars().all()

    for repo in repos:
        try:
            await check_repo(repo)
        except Exception as e:
            logger.error(f"Polling error for repo {repo.id}: {e}")


async def check_repo(repo: GitHubRepo):
    github_token = decrypt_value(repo.github_token)
    connector = GitHubConnector(github_token)

    # Get latest commit SHA on default branch
    repo_info = await connector.get_repo(repo.owner, repo.repo_name)
    branch = repo_info.get("default_branch", "main")

    branch_data = await connector._get(
        f"{GITHUB_API}/repos/{repo.owner}/{repo.repo_name}/branches/{branch}"
    )
    latest_sha = branch_data["commit"]["sha"]

    if repo.needs_sync:  # resumed after a pause: full sync (unchanged files are skipped)
        await resume_sync(repo, connector, github_token, branch, latest_sha)
        return

    if latest_sha == repo.last_commit_sha:
        return  # No new commits

    logger.info(f"New commit detected in {repo.owner}/{repo.repo_name}: {latest_sha}")

    # Get changed files between old and new commit
    if repo.last_commit_sha:
        compare_data = await connector._get(
            f"{GITHUB_API}/repos/{repo.owner}/{repo.repo_name}/compare/{repo.last_commit_sha}...{latest_sha}"
        )
        all_files = [f["filename"] for f in compare_data.get("files", [])]
    else:
        all_files = await connector.discover_doc_files(repo.owner, repo.repo_name, branch)

    # Filter to doc files
    DOC_EXTENSIONS = {".md", ".mdx", ".rst", ".txt"}
        # Keep only documentation files (same rule as discovery and webhooks)
    doc_files = [f for f in all_files if is_doc_path(f)]

    async with AsyncSessionLocal() as db:
        project = await db.get(Project, repo.project_id)
        if not project:
            return

        if doc_files:
            await enqueue_github_incremental_ingest(
                repo_id=repo.id,
                project_id=repo.project_id,
                namespace_id=project.namespace_id,
                owner=repo.owner,
                repo_name=repo.repo_name,
                changed_doc_files=doc_files,
                commit_sha=latest_sha,
                github_token=github_token,
            )

        # Update last commit SHA
        repo_obj = await db.get(GitHubRepo, repo.id)
        if repo_obj:
            repo_obj.last_commit_sha = latest_sha
        await db.commit()

async def resume_sync(repo: GitHubRepo, connector, github_token: str, branch: str, latest_sha: str):
    doc_files = await connector.discover_doc_files_checked(repo.owner, repo.repo_name, branch)
    async with AsyncSessionLocal() as db:
        project = await db.get(Project, repo.project_id)
        repo_obj = await db.get(GitHubRepo, repo.id)
        if not project or not repo_obj:
            return
        await enqueue_github_initial_ingest(
            repo_id=repo.id, project_id=project.id, namespace_id=project.namespace_id,
            owner=repo.owner, repo_name=repo.repo_name, doc_files=doc_files, github_token=github_token,
        )
        repo_obj.needs_sync = False
        repo_obj.last_commit_sha = latest_sha
        await db.commit()


async def run_polling_worker():
    logger.info("GitHub polling worker started")
    while True:
        try:
            await poll_repos()
        except Exception as e:
            logger.error(f"Polling scan error: {e}", exc_info=True)
        await asyncio.sleep(POLL_CHECK_INTERVAL)


if __name__ == "__main__":
    asyncio.run(run_polling_worker())
