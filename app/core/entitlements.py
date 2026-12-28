"""What is LIVE on a user's plan. Paused things keep all their data; they just don't run and can't be changed."""
from dataclasses import dataclass

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import PLAN_LIMITS
from app.core.analytics import usage_totals
from app.core.db.models import APIKey, GitHubRepo, HostedBot, Project, User

KINDS = ("github", "hosted", "api")  # github first: bots and APIs built on a repo need that repo to be live
LIMIT_KEYS = {"github": "github_repos", "hosted": "hosted_bots", "api": "api_projects"}
PAUSED = "This is paused on your current plan. Choose it under 'Live resources' or upgrade your plan."


@dataclass
class Item:
    kind: str
    project: Project
    obj: object  # the row that holds the on/off flag
    flag: str

    @property
    def live(self) -> bool:
        return bool(getattr(self.obj, self.flag))

    def set_live(self, value: bool) -> None:
        if value and not self.live and self.kind == "github":
            self.obj.needs_sync = True  # catch up on commits missed while paused
        setattr(self.obj, self.flag, value)


async def load_resources(db: AsyncSession, user: User) -> dict[str, list[Item]]:
    mine = (Project.user_id == user.id, Project.deleted_at.is_(None))
    repos = (await db.execute(select(Project, GitHubRepo).join(GitHubRepo, GitHubRepo.project_id == Project.id)
                              .where(*mine))).all()
    bots = (await db.execute(select(Project, HostedBot).join(HostedBot, HostedBot.project_id == Project.id)
                             .where(*mine))).all()
    has_public_key = select(APIKey.project_id).where(APIKey.is_public.is_(True))
    apis = (await db.execute(select(Project).where(
        *mine, (Project.type == "api") | ((Project.type == "github") & Project.id.in_(has_public_key))
    ))).scalars().all()
    return {
        "github": [Item("github", p, r, "sync_active") for p, r in repos],
        "hosted": [Item("hosted", p, b, "is_active") for p, b in bots],
        "api": [Item("api", p, p, "api_active") for p in apis],
    }


async def usage_by_namespace(db: AsyncSession, resources: dict) -> dict:
    return await usage_totals(db, list({i.project.namespace_id for items in resources.values() for i in items}))


async def apply_limits(db: AsyncSession, user: User) -> int:
    """Fit resources into the plan. Keeps what is already live, then the busiest. Returns how many are paused."""
    resources = await load_resources(db, user)
    usage = await usage_by_namespace(db, resources)
    live_repos, paused = set(), 0
    plan = "free" if user.suspended_at or user.purge_requested_at else user.plan  # blocked: all offline

    def priority(item: Item):
        tokens = usage.get(item.project.namespace_id, {}).get("tokens_30d", 0)
        return (not item.live, -tokens, item.project.created_at)

    for kind in KINDS:
        limit, used = PLAN_LIMITS[plan][LIMIT_KEYS[kind]], 0
        for item in sorted(resources[kind], key=priority):
            eligible = kind == "github" or item.project.type != "github" or item.project.id in live_repos
            on = eligible and used < limit
            item.set_live(on)
            if on:
                used += 1
                if kind == "github":
                    live_repos.add(item.project.id)
            else:
                paused += 1
    await db.flush()
    return paused


def require_api_live(project: Project) -> None:
    if not project.api_active:
        raise HTTPException(403, PAUSED)


async def require_bot_live(db: AsyncSession, project: Project) -> None:
    if not await db.scalar(select(HostedBot.is_active).where(HostedBot.project_id == project.id)):
        raise HTTPException(403, PAUSED)


async def require_project_live(db: AsyncSession, user: User, project: Project) -> None:
    """Call before any change to a project (upload, re-ingest, re-sync, settings ...)."""
    if project.type == "instant":
        return
    if user.plan == "free":
        raise HTTPException(403, "Subscribe to a paid plan to manage this project.")
    if project.type == "github":
        if not await db.scalar(select(GitHubRepo.sync_active).where(GitHubRepo.project_id == project.id)):
            raise HTTPException(403, PAUSED)
    elif project.type == "hosted":
        await require_bot_live(db, project)
    else:
        require_api_live(project)