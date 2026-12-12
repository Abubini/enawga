"""Dashboard analytics: the overview page, per-project analysis, per-project token usage and FAQ export."""
import re
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from sqlalchemy import and_, case, distinct, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from app.config import PLAN_LIMITS, rate_limit
from app.core.analytics import (
    FAQ_DEFAULT_DAYS, FAQ_DEFAULT_MIN, FAQ_MIN_ALLOWED, faq_to_csv, load_faq, snippet, usage_totals,
)
from app.core.auth.dependencies import get_current_active_user
from app.core.db.database import get_db
from app.core.db.models import (
    ChatLog, Document, GitHubDocFile, GitHubRepo, HostedBot, MonthlyUsage, Notification, Project, User,
)
from app.core.github_source import project_has_api, publish_flags
from app.core.rag.reranker import CONFIDENCE_THRESHOLD
from app.middleware.rate_limit import check_rate_limit

from app.core.rag.markers import NO_ANSWER_MARKER, clean_answer
from app.core.rag.smalltalk import classify_smalltalk

router = APIRouter()


def _limit(value) -> int | None:
    """JSON can't carry infinity: None means 'unlimited'."""
    return None if value == float("inf") else int(value)


# ── Building blocks shared by the overview and the per-project page ───────────────

async def _load_projects(db: AsyncSession, user: User, only_id: str | None = None) -> dict:
    query = select(Project).where(Project.user_id == user.id, Project.deleted_at.is_(None), Project.type != "instant")
    if only_id:
        query = query.where(Project.id == only_id)
    projects = (await db.execute(query.order_by(Project.created_at.desc()))).scalars().all()
    ids = [p.id for p in projects]
    flags = await publish_flags(db, ids)

    repos = {}
    if ids:
        repos = {r.project_id: r for r in (await db.execute(
            select(GitHubRepo).where(GitHubRepo.project_id.in_(ids)))).scalars().all()}

    doc_total, doc_failed = {}, {}
    if ids:
        for project_id, status, count in (await db.execute(
            select(Document.project_id, Document.status, func.count(Document.id))
            .where(Document.project_id.in_(ids)).group_by(Document.project_id, Document.status)
        )).all():
            doc_total[project_id] = doc_total.get(project_id, 0) + count
            if status == "failed":
                doc_failed[project_id] = count
        for repo in repos.values():
            doc_total[repo.project_id] = await db.scalar(
                select(func.count(GitHubDocFile.id)).where(GitHubDocFile.repo_id == repo.id)) or 0

    return {"projects": projects, "ids": ids, "flags": flags, "repos": repos,
            "doc_total": doc_total, "doc_failed": doc_failed}


async def _period_stats(db: AsyncSession, namespaces: list[str], since: datetime) -> dict:
    A = ChatLog
    stats = {}
    if not namespaces:
        return stats
    for ns, queries, tokens, avg_score, last, visitors in (await db.execute(
        select(
            A.namespace_id, func.count(A.id), func.coalesce(func.sum(A.tokens_used), 0),
            func.avg(A.retrieval_score), func.max(A.created_at), func.count(distinct(A.session_id)),
        ).where(A.namespace_id.in_(namespaces), A.role == "assistant", A.created_at >= since)
        .group_by(A.namespace_id)
    )).all():
        stats[ns] = {
            "queries": queries, "tokens": int(tokens), "visitors": visitors,
            "avg_score": round(float(avg_score), 2) if avg_score is not None else None,
            "last_activity": last,
        }
    return stats


def _build_rows(ctx: dict, stats: dict, usage: dict) -> tuple[list[dict], dict]:
    rows, counts = [], {"github": 0, "hosted": 0, "api": 0}
    for p in ctx["projects"]:
        kinds = ["github"] if p.type == "github" else [p.type]
        if p.type == "github":
            if ctx["flags"][p.id]["hosted"]:
                kinds.append("hosted")
            if ctx["flags"][p.id]["api"]:
                kinds.append("api")
        for kind in kinds:
            counts[kind] += 1
        repo = ctx["repos"].get(p.id)
        s = stats.get(p.namespace_id, {})
        u = usage.get(p.namespace_id, {})
        rows.append({
            "id": p.id,
            "name": p.name,
            "source": "github" if p.type == "github" else "upload",
            "kinds": kinds,                      # what it is published as: github / hosted / api
            "repo_id": repo.id if repo else None,
            "status": p.status,
            "documents": ctx["doc_total"].get(p.id, 0),
            "failed_documents": ctx["doc_failed"].get(p.id, 0),
            "tracking_mode": repo.tracking_mode if repo else None,
            "created_at": p.created_at,
            "queries": s.get("queries", 0),
            "tokens": s.get("tokens", 0),
            "tokens_month": u.get("tokens_month", 0),
            "visitors": s.get("visitors", 0),
            "avg_score": s.get("avg_score"),
            "last_activity": s.get("last_activity"),
        })
    return rows, counts


async def _activity(
    db: AsyncSession, namespaces: list[str], ns_name: dict, ns_id: dict, days: int, now: datetime,
    gap_limit: int = 10, top_limit: int = 8, recent_limit: int = 8,
) -> dict:
    """Timeline, languages, answer quality, knowledge gaps, top questions and recent conversations."""
    empty = {"timeline": [], "languages": [], "quality": {}, "knowledge_gaps": [], "top_questions": [], "recent": [],
             "totals": {"queries": 0, "tokens": 0, "prev_queries": 0, "prev_tokens": 0}}
    if not namespaces:
        return empty

    A = ChatLog
    since = now - timedelta(days=days)
    prev_since = since - timedelta(days=days)
    in_scope = and_(A.namespace_id.in_(namespaces), A.role == "assistant")

    day = func.date_trunc("day", func.timezone("UTC", A.created_at))
    per_day = {
        d.date(): (q, int(t), v)
        for d, q, t, v in (await db.execute(
            select(day, func.count(A.id), func.coalesce(func.sum(A.tokens_used), 0), func.count(distinct(A.session_id)))
            .where(in_scope, A.created_at >= since).group_by(day)
        )).all()
    }
    start = (now - timedelta(days=days - 1)).date()
    timeline = []
    for i in range(days):
        d = start + timedelta(days=i)
        q, t, v = per_day.get(d, (0, 0, 0))
        timeline.append({"date": d.isoformat(), "queries": q, "tokens": t, "visitors": v})

    languages = [
        {"language": lang or "unknown", "count": n}
        for lang, n in (await db.execute(
            select(A.detected_language, func.count(A.id)).where(in_scope, A.created_at >= since)
            .group_by(A.detected_language).order_by(func.count(A.id).desc()).limit(8)
        )).all()
    ]

    conf = A.retrieval_score                                     # NULL = small talk (never went through search)
    flagged = A.content.startswith(NO_ANSWER_MARKER, autoescape=True)   # the assistant said it couldn't answer
    q_total, q_doc, q_unanswered, q_social, q_cached, visitors, avg_tokens = (await db.execute(
        select(
            func.count(A.id),
            func.coalesce(func.sum(case((conf.is_not(None), 1), else_=0)), 0),
            func.coalesce(func.sum(case((and_(conf.is_not(None), flagged), 1), else_=0)), 0),
            func.coalesce(func.sum(case((conf.is_(None), 1), else_=0)), 0),
            func.coalesce(func.sum(case((and_(A.tokens_used == 0, conf.is_not(None)), 1), else_=0)), 0),
            func.count(distinct(A.session_id)),
            func.avg(case((and_(A.tokens_used > 0, conf.is_not(None)), A.tokens_used))),
        ).where(in_scope, A.created_at >= since)
    )).one()
    doc_questions, unanswered = int(q_doc), int(q_unanswered)
    quality = {
        "total_queries": q_total,
        "visitors": visitors,
        "answered_pct": round(100 * (doc_questions - unanswered) / doc_questions) if doc_questions else None,
        "low_confidence": unanswered,        # questions the assistant could not answer from the documents
        "small_talk": int(q_social),
        "cache_hits": int(q_cached),
        "cache_hit_pct": round(100 * int(q_cached) / q_total) if q_total else None,
        "avg_tokens_per_answer": round(float(avg_tokens)) if avg_tokens is not None else None,
        "tokens_saved_by_cache": round(float(avg_tokens) * int(q_cached)) if avg_tokens is not None else 0,
    }

    prev = (await db.execute(
        select(func.count(A.id), func.coalesce(func.sum(A.tokens_used), 0))
        .where(in_scope, A.created_at >= prev_since, A.created_at < since)
    )).one()

    # Question text lives on the 'user' row written in the same transaction (same session + timestamp)
    U = aliased(ChatLog)
    pair = and_(U.session_id == A.session_id, U.created_at == A.created_at, U.role == "user", U.namespace_id == A.namespace_id)
    group_key = func.lower(func.trim(U.content))

    def _question_rows(condition, limit):
        return (
            select(
                func.max(U.content), A.namespace_id, func.count(A.id), func.max(A.created_at), func.min(conf),
                func.max(A.detected_language),
            )
            .select_from(A).join(U, pair)
            .where(in_scope, A.created_at >= since, conf.is_not(None), condition)   # small talk has no score: left out
            .group_by(group_key, A.namespace_id)
            .order_by(func.count(A.id).desc(), func.max(A.created_at).desc()).limit(limit * 3)
        )

    def _real_questions(rows, limit):
        """Drop greetings that slipped through search (e.g. misspelled ones), then keep `limit`."""
        return [r for r in rows if not classify_smalltalk(r[0])][:limit]

    gaps, top_questions, recent = [], [], []
    for question, ns, n, last, score, lang in _real_questions((await db.execute(_question_rows(flagged, gap_limit))).all(), gap_limit):
        gaps.append({"question": snippet(question, 200), "project_id": ns_id[ns], "project": ns_name[ns], "count": n,
                     "last_asked": last, "language": lang or "unknown"})
    for question, ns, n, last, score, lang in _real_questions((await db.execute(_question_rows(~flagged, top_limit))).all(), top_limit):
        top_questions.append({"question": snippet(question, 200), "project_id": ns_id[ns], "project": ns_name[ns],
                              "count": n, "language": lang or "unknown"})

    recent_rows = (await db.execute(
        select(U.content, A.content, A.namespace_id, A.created_at, conf, A.detected_language)
        .select_from(A).join(U, pair)
        .where(in_scope, conf.is_not(None))                                      # not small talk
        .order_by(A.created_at.desc()).limit(recent_limit * 3)
    )).all()
    for question, answer, ns, when, score, lang in [r for r in recent_rows if not classify_smalltalk(r[0])][:recent_limit]:
        recent.append({
            "question": snippet(question, 200), "answer": snippet(clean_answer(answer)), "project": ns_name[ns],
            "project_id": ns_id[ns], "time": when, "language": lang or "unknown",
            "answered": not answer.startswith(NO_ANSWER_MARKER),
        })

    return {
        "timeline": timeline, "languages": languages, "quality": quality,
        "knowledge_gaps": gaps, "top_questions": top_questions, "recent": recent,
        "totals": {
            "queries": sum(t["queries"] for t in timeline), "tokens": sum(t["tokens"] for t in timeline),
            "prev_queries": prev[0], "prev_tokens": int(prev[1]),
        },
    }


# ── Overview ──────────────────────────────────────────────────────────────────────

@router.get("/overview")
async def get_overview(
    days: int = Query(30, ge=7, le=90),
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    now = datetime.now(timezone.utc)
    since = now - timedelta(days=days)
    limits = PLAN_LIMITS[user.plan]

    ctx = await _load_projects(db, user)
    projects = ctx["projects"]
    namespaces = [p.namespace_id for p in projects]
    stats = await _period_stats(db, namespaces, since)
    usage_by_ns = await usage_totals(db, namespaces, now)
    rows, counts = _build_rows(ctx, stats, usage_by_ns)

    total_projects = sum(counts.values())   # a GitHub repo with a chatbot AND an API counts as 3
    plan_meters = [
        {"key": "hosted", "label": "Hosted chatbots", "used": counts["hosted"], "limit": _limit(limits["hosted_bots"])},
        {"key": "api", "label": "Plug & Play APIs", "used": counts["api"], "limit": _limit(limits["api_projects"])},
        {"key": "github", "label": "GitHub repositories", "used": counts["github"], "limit": _limit(limits["github_repos"])},
    ]

    # Usage this month + history
    year_month = now.strftime("%Y-%m")
    history_rows = (await db.execute(
        select(MonthlyUsage).where(MonthlyUsage.user_id == user.id).order_by(MonthlyUsage.year_month.desc()).limit(6)
    )).scalars().all()
    by_month = {m.year_month: m for m in history_rows}
    months = []
    y, m = now.year, now.month
    for _ in range(6):
        key = f"{y}-{m:02d}"
        row = by_month.get(key)
        months.append({"month": key, "tokens": row.total_tokens if row else 0, "queries": row.total_queries if row else 0})
        m -= 1
        if m == 0:
            y, m = y - 1, 12
    months.reverse()
    current = by_month.get(year_month)
    token_limit = _limit(limits["monthly_tokens"])
    used_tokens = current.total_tokens if current else 0

    activity = await _activity(
        db, namespaces, {p.namespace_id: p.name for p in projects}, {p.namespace_id: p.id for p in projects}, days, now,
    )
    quality = activity["quality"]

    # Things that need attention
    alerts = []
    if token_limit:
        pct = used_tokens / token_limit
        if pct >= 1:
            alerts.append({"level": "danger", "title": "Monthly token limit reached",
                           "message": f"You've used all {token_limit:,} tokens included in your plan this month.",
                           "link": "/app/billing", "action": "Upgrade plan"})
        elif pct >= 0.8:
            alerts.append({"level": "warning", "title": "You're close to your monthly token limit",
                           "message": f"{round(pct * 100)}% of your {token_limit:,} tokens are used.",
                           "link": "/app/billing", "action": "View plans"})
    for p in projects:
        if p.type == "github" and p.status == "failed":
            alerts.append({"level": "danger", "title": f"{p.name} failed to sync",
                           "message": "None of the documentation files could be indexed. Check the token and re-sync.",
                           "link": f"/app/github/{ctx['repos'][p.id].id}" if p.id in ctx["repos"] else "/app/github",
                           "action": "Open repository"})
    failed_docs = sum(ctx["doc_failed"].values())
    if failed_docs:
        alerts.append({"level": "warning", "title": f"{failed_docs} document(s) failed to index",
                       "message": "Open the project and re-ingest or replace the failed files.", "link": None, "action": None})
    for meter in plan_meters:
        if meter["limit"] is not None and meter["limit"] > 0 and meter["used"] >= meter["limit"] and user.plan != "enterprise":
            alerts.append({"level": "info", "title": f"{meter['label']} limit reached",
                           "message": f"Your plan includes {meter['limit']} and you're using {meter['used']}.",
                           "link": "/app/billing", "action": "Upgrade plan"})
    if quality.get("low_confidence"):
        alerts.append({"level": "info", "title": f"{quality['low_confidence']} question(s) your assistants couldn't answer well",
                       "message": "See 'Knowledge gaps' below and add or update documentation to cover them.",
                       "link": None, "action": None})
    unread = await db.scalar(
        select(func.count(Notification.id)).where(Notification.user_id == user.id, Notification.is_read.is_(False)))
    if unread:
        alerts.append({"level": "info", "title": f"{unread} unread notification(s)", "message": "", "link": "/app/notifications", "action": "Open"})

    return {
        "range_days": days,
        "plan": user.plan,
        "usage": {
            "year_month": year_month, "tokens": used_tokens, "token_limit": token_limit,
            "queries": current.total_queries if current else 0,
        },
        "projects": {"total": total_projects, "counts": counts, "meters": plan_meters, "rows": rows},
        "timeline": activity["timeline"],
        "totals": activity["totals"],
        "monthly": months,
        "languages": activity["languages"],
        "quality": quality,
        "knowledge_gaps": activity["knowledge_gaps"],
        "top_questions": activity["top_questions"],
        "recent": activity["recent"],
        "alerts": alerts,
    }


# ── One project ───────────────────────────────────────────────────────────────────

async def _owned_project_ctx(db: AsyncSession, user: User, project_id: str) -> dict:
    ctx = await _load_projects(db, user, only_id=project_id)
    if not ctx["projects"]:
        raise HTTPException(status_code=404, detail="Project not found")
    return ctx


@router.get("/projects/{project_id}/usage")
async def get_project_usage(
    project_id: str,
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    """Tokens and conversations used by ONE project (light call, used on every project page and card)."""
    ctx = await _owned_project_ctx(db, user, project_id)
    project = ctx["projects"][0]
    u = (await usage_totals(db, [project.namespace_id])).get(project.namespace_id, {})
    token_limit = _limit(PLAN_LIMITS[user.plan]["monthly_tokens"])
    tokens_month = u.get("tokens_month", 0)
    return {
        "project_id": project.id,
        "name": project.name,
        "tokens_month": tokens_month,
        "tokens_30d": u.get("tokens_30d", 0),
        "tokens_total": u.get("tokens_total", 0),
        "conversations_month": u.get("conversations_month", 0),
        "conversations_30d": u.get("conversations_30d", 0),
        "conversations_total": u.get("conversations_total", 0),
        "token_limit": token_limit,
        "plan_share_pct": round(100 * tokens_month / token_limit, 1) if token_limit else None,
        "last_activity": u.get("last_activity"),
    }


@router.get("/projects/{project_id}")
async def get_project_analytics(
    project_id: str,
    days: int = Query(30, ge=7, le=90),
    faq_min: int = Query(FAQ_DEFAULT_MIN, ge=FAQ_MIN_ALLOWED, le=1000),
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    """Everything about one project: usage, activity, answer quality, knowledge gaps, FAQ and recent conversations."""
    now = datetime.now(timezone.utc)
    ctx = await _owned_project_ctx(db, user, project_id)
    project = ctx["projects"][0]
    ns = project.namespace_id
    since = now - timedelta(days=days)

    stats = await _period_stats(db, [ns], since)
    usage_by_ns = await usage_totals(db, [ns], now)
    rows, _ = _build_rows(ctx, stats, usage_by_ns)
    row = rows[0]

    # What this project is published as, with the details needed to manage it
    repo = ctx["repos"].get(project.id)
    bot = await db.scalar(select(HostedBot).where(HostedBot.project_id == project.id))
    api_enabled = project.type == "api" or await project_has_api(db, project.id)
    publishing = {
        "github": {
            "repo_id": repo.id, "repo": f"{repo.owner}/{repo.repo_name}", "repo_url": repo.repo_url,
            "tracking_mode": repo.tracking_mode, "last_commit_sha": repo.last_commit_sha,
        } if repo else None,
        "hosted": {"bot_id": project.id, "name": bot.name, "public_url": bot.public_url, "is_active": bot.is_active} if bot else None,
        "api": {"enabled": bool(api_enabled)},
    }

    activity = await _activity(
        db, [ns], {ns: project.name}, {ns: project.id}, days, now, gap_limit=15, top_limit=10, recent_limit=15,
    )
    u = usage_by_ns.get(ns, {})
    token_limit = _limit(PLAN_LIMITS[user.plan]["monthly_tokens"])
    faq = await load_faq(db, [ns], {ns: project.name}, FAQ_DEFAULT_DAYS, faq_min)

    return {
        "range_days": days,
        "plan": user.plan,
        "project": row,
        "publishing": publishing,
        "usage": {
            "tokens_month": u.get("tokens_month", 0), "tokens_30d": u.get("tokens_30d", 0), "tokens_total": u.get("tokens_total", 0),
            "conversations_month": u.get("conversations_month", 0), "conversations_total": u.get("conversations_total", 0),
            "token_limit": token_limit,
            "plan_share_pct": round(100 * u.get("tokens_month", 0) / token_limit, 1) if token_limit else None,
        },
        "timeline": activity["timeline"],
        "totals": activity["totals"],
        "languages": activity["languages"],
        "quality": activity["quality"],
        "knowledge_gaps": activity["knowledge_gaps"],
        "top_questions": activity["top_questions"],
        "recent": activity["recent"],
        "faq": {"min_count": faq_min, "days": FAQ_DEFAULT_DAYS, "items": faq[:25], "total": len(faq)},
    }


# ── FAQ export ────────────────────────────────────────────────────────────────────

def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40] or "project"


@router.get("/faq.csv")
async def export_faq(
    project_id: str | None = Query(None),
    days: int = Query(FAQ_DEFAULT_DAYS, ge=7, le=365),
    min_count: int = Query(FAQ_DEFAULT_MIN, ge=FAQ_MIN_ALLOWED, le=1000),
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    """CSV of frequently asked questions (asked at least `min_count` times). One project, or all of yours."""
    await check_rate_limit(f"ratelimit:faqexport:{user.id}", **rate_limit("faq_export"), what="exports")
    ctx = await _owned_project_ctx(db, user, project_id) if project_id else await _load_projects(db, user)
    projects = ctx["projects"]
    names = {p.namespace_id: p.name for p in projects}
    items = await load_faq(db, list(names), names, days, min_count)

    label = _slug(projects[0].name) if project_id else "all-projects"
    filename = f"faq-{label}-{datetime.now(timezone.utc).strftime('%Y-%m-%d')}.csv"
    # The BOM makes Excel read the file as UTF-8, so Amharic / Oromo text displays correctly
    body = "\ufeff" + faq_to_csv(items)
    return Response(
        content=body.encode("utf-8"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"', "Cache-Control": "no-store"},
    )