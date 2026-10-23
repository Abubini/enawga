"""Helpers for GitHub projects that are published as a hosted chatbot and/or a Plug & Play API."""
from fastapi import HTTPException
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db.models import APIKey, GitHubDocFile, GitHubRepo, HostedBot, Project, User


async def get_owned_github_repo(db: AsyncSession, user: User, repo_id: str) -> tuple[GitHubRepo, Project]:
    """The connected repo + its project, only if it belongs to this user and is still connected."""
    repo = await db.get(GitHubRepo, repo_id)
    project = await db.get(Project, repo.project_id) if repo else None
    if not repo or not project or project.user_id != user.id or project.deleted_at is not None:
        raise HTTPException(status_code=404, detail="GitHub repository not found")
    return repo, project


async def github_source_info(db: AsyncSession, project: Project) -> dict | None:
    """Describes where a project's knowledge comes from. None for projects fed by uploaded files."""
    if project.type != "github":
        return None
    repo = await db.scalar(select(GitHubRepo).where(GitHubRepo.project_id == project.id))
    if not repo:
        return None
    indexed = await db.scalar(select(func.count(GitHubDocFile.id)).where(GitHubDocFile.repo_id == repo.id))
    return {
        "type": "github",
        "repo_id": repo.id,
        "repo": f"{repo.owner}/{repo.repo_name}",
        "repo_url": repo.repo_url,
        "indexed_files": indexed or 0,
        "last_commit_sha": repo.last_commit_sha,
    }


async def project_has_api(db: AsyncSession, project_id: str) -> bool:
    """A project counts as 'Plug & Play API enabled' when it has its public key row."""
    return bool(await db.scalar(
        select(func.count(APIKey.id)).where(APIKey.project_id == project_id, APIKey.is_public.is_(True))
    ))


async def publish_flags(db: AsyncSession, project_ids: list[str]) -> dict[str, dict]:
    """For each project id: is it published as a hosted chatbot / as a Plug & Play API?"""
    if not project_ids:
        return {}
    bots = set((await db.execute(
        select(HostedBot.project_id).where(HostedBot.project_id.in_(project_ids))
    )).scalars().all())
    apis = set((await db.execute(
        select(APIKey.project_id).where(APIKey.project_id.in_(project_ids), APIKey.is_public.is_(True))
    )).scalars().all())
    return {pid: {"hosted": pid in bots, "api": pid in apis} for pid in project_ids}


async def detach_publishing(db: AsyncSession, project_id: str) -> None:
    """Remove the hosted chatbot and all API keys of a project (the project itself is left alone)."""
    await db.execute(delete(HostedBot).where(HostedBot.project_id == project_id))
    await db.execute(delete(APIKey).where(APIKey.project_id == project_id))