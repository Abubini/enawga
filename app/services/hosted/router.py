"""Hosted Chatbot: permanent, shareable chatbots for businesses."""
import uuid
import re
import secrets
from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Request, BackgroundTasks
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, delete as sql_delete

from app.core.db.database import get_db
from app.core.db.models import User, Project, HostedBot, Document, ChatLog
from app.core.db.schemas import (
    CreateBotRequest, UpdateBotSettingsRequest, BotResponse, PublicChatRequest, VerifyBotPasswordRequest
)
from app.core.auth.dependencies import get_current_active_user, require_plan
from app.core.auth.password import hash_password, verify_password
from app.core.auth.jwt import create_access_token
from app.core.storage.r2 import upload_file
from app.core.rag.query import run_query_pipeline
from app.core.rag.vector_store import create_collection, delete_collection
from app.middleware.rate_limit import check_rate_limit
from app.workers.jobs import enqueue_ingest
from app.config import settings, PLAN_LIMITS, ALLOWED_EXTENSIONS


from datetime import datetime, timezone, timedelta
from jose import jwt as jose_jwt, JWTError
from app.core.auth.jwt import decode_access_token
from app.middleware.rate_limit import check_rate_limit, get_client_ip

from app.core.rag.sse import sse_response

from app.core.github_source import get_owned_github_repo, github_source_info

from app.core.entitlements import require_bot_live, require_project_live
from app.core.project_cleanup import purge_project

from app.config import settings, PLAN_LIMITS, rate_limit, ALLOWED_EXTENSIONS
BOT_TOKEN_EXPIRE_HOURS = settings.BOT_TOKEN_EXPIRE_HOURS

router = APIRouter()
BOT_TOKEN_EXPIRE_HOURS = 12
# ── Public chat limits (tune for your traffic) ───────────────────────────────
VISITOR_LIMIT, VISITOR_WINDOW = 40, 600   # per browser/visitor
IP_LIMIT, IP_WINDOW = 150, 600            # per IP per bot (high: offices & mobile networks share IPs)
BOT_LIMIT, BOT_WINDOW = 500, 60           # whole-bot burst protection


def _create_bot_token(project_id: str) -> str:
    now = datetime.now(timezone.utc)
    return jose_jwt.encode(
        {
            "sub": project_id,
            "iat": now,
            "exp": now + timedelta(hours=BOT_TOKEN_EXPIRE_HOURS),
            "type": "bot",
        },
        settings.SECRET_KEY,
        algorithm=settings.JWT_ALGORITHM,
    )


def _bot_token_is_valid(token: str, project_id: str) -> bool:
    try:
        payload = jose_jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.JWT_ALGORITHM])
    except JWTError:
        return False
    return payload.get("type") == "bot" and payload.get("sub") == project_id


_SLUG_SUFFIX = re.compile(r"-([0-9a-f]{6})$")


async def _resolve_bot(db: AsyncSession, identifier: str) -> HostedBot | None:
    """Find a bot by its public slug (shared link) or by its project/bot id."""
    bot = await db.scalar(select(HostedBot).where(HostedBot.slug == identifier))
    if bot:
        return bot
    match = _SLUG_SUFFIX.search(identifier)
    if match:
        # An older link from before the bot was renamed: the 6-character code at the end never changes
        bot = await db.scalar(select(HostedBot).where(HostedBot.slug.like(f"%-{match.group(1)}")))
        if bot:
            return bot
    try:
        uuid.UUID(identifier)
    except ValueError:
        return None
    return await db.scalar(select(HostedBot).where(HostedBot.project_id == identifier))


def _slugify(name: str, suffix: str | None = None) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:80].strip("-") or "bot"
    return f"{base}-{suffix or secrets.token_hex(3)}"   # the slug column holds 100 characters


async def _check_bot_limit(user: User, db: AsyncSession):
    count = await db.scalar(
        select(func.count(HostedBot.id))
        .join(Project, HostedBot.project_id == Project.id)
        .where(Project.user_id == user.id, Project.deleted_at.is_(None))
    )
    limit = PLAN_LIMITS[user.plan]["hosted_bots"]
    if limit != float("inf") and count >= limit:
        raise HTTPException(status_code=403, detail=f"Plan limit reached: max {int(limit)} hosted bots")

async def _create_bot_from_github(body: CreateBotRequest, user: User, db: AsyncSession):
    """Publish a connected GitHub repo as a hosted chatbot: same project, a chatbot on top. No new project is created."""
    repo, project = await get_owned_github_repo(db, user, body.github_repo_id)
    await require_project_live(db, user, project)
    if await db.scalar(select(HostedBot).where(HostedBot.project_id == project.id)):
        raise HTTPException(status_code=409, detail="This repository already has a hosted chatbot.")

    slug = _slugify(body.name)
    public_url = f"{settings.FRONTEND_URL}/bot/{slug}"
    db.add(HostedBot(
        id=str(uuid.uuid4()),
        project_id=project.id,
        slug=slug,
        public_url=public_url,
        name=body.name,
        welcome_message=body.welcome_message,
        theme_color=body.theme_color,
    ))
    await db.flush()
    return {"bot_id": project.id, "public_url": public_url, "slug": slug}


async def _bot_payload(bot: HostedBot, project: Project, db: AsyncSession) -> dict:
    data = BotResponse.model_validate(bot).model_dump(mode="json")
    data["source"] = await github_source_info(db, project)   # None for upload-based bots
    return data

@router.post("/create")
async def create_bot(
    body: CreateBotRequest,
    user: User = Depends(require_plan("pro")),
    db: AsyncSession = Depends(get_db),
):
    await _check_bot_limit(user, db)
    if body.github_repo_id:
        return await _create_bot_from_github(body, user, db)

    bot_id = str(uuid.uuid4())
    namespace_id = f"hosted-{bot_id}"
    slug = _slugify(body.name)
    public_url = f"{settings.FRONTEND_URL}/bot/{slug}"

    project = Project(
        id=bot_id,
        user_id=user.id,
        name=body.name,
        type="hosted",
        namespace_id=namespace_id,
        status="ready",
    )
    db.add(project)
    await db.flush()

    await create_collection(namespace_id)

    bot = HostedBot(
        id=str(uuid.uuid4()),
        project_id=bot_id,
        slug=slug,
        public_url=public_url,
        name=body.name,
        welcome_message=body.welcome_message,
        theme_color=body.theme_color,
    )
    db.add(bot)
    await db.flush()

    return {"bot_id": bot_id, "public_url": public_url, "slug": slug}

@router.get("/public/{identifier}")
async def get_public_bot_info(identifier: str, db: AsyncSession = Depends(get_db)):
    """Public, no-auth info the shared chat page needs (theme, welcome text, password flag)."""
    bot = await _resolve_bot(db, identifier)
    if not bot or not bot.is_active:
        raise HTTPException(status_code=404, detail="Bot not found")
    project = await db.get(Project, bot.project_id)
    if not project or project.deleted_at is not None:
        raise HTTPException(status_code=404, detail="Bot not found")
    return {
        "bot_id": bot.project_id,
        "slug": bot.slug,
        "name": bot.name,
        "welcome_message": bot.welcome_message,
        "theme_color": bot.theme_color,
        "logo_url": bot.logo_url,
        "requires_password": bool(bot.password_hash),
    }

@router.post("/{bot_id}/upload")
async def upload_bot_doc(
    bot_id: str,
    files: list[UploadFile] = File(...),
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    import magic

    project = await db.get(Project, bot_id)
    if not project or project.user_id != user.id or project.deleted_at is not None:
        raise HTTPException(status_code=404, detail="Bot not found")
    await require_project_live(db, user, project)

    if project.type == "github":
        raise HTTPException(
            status_code=400,
            detail="This chatbot's knowledge comes from a GitHub repository. Update the docs in the repo (or re-sync) instead of uploading files.",
        )

    limits = PLAN_LIMITS[user.plan]
    max_bytes = limits["file_size_mb"] * 1024 * 1024
    max_docs = limits["docs_per_project"]
    existing = await db.scalar(select(func.count(Document.id)).where(Document.project_id == bot_id))
    if max_docs != float("inf") and existing + len(files) > max_docs:
        raise HTTPException(
            status_code=403,
            detail=f"Plan limit reached: max {int(max_docs)} documents per project (this project has {existing}).",
        )

    # Validate the whole batch first so a bad file doesn't leave half the batch uploaded
    prepared = []
    for file in files:
        name = (file.filename or "upload").replace("/", "_").replace("\\", "_")
        ext = ("." + name.rsplit(".", 1)[-1].lower()) if "." in name else ""
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{ext or name}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
            )
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail=f"'{name}' is empty.")
        if len(content) > max_bytes:
            raise HTTPException(status_code=413, detail=f"'{name}' exceeds the {limits['file_size_mb']}MB limit.")
        prepared.append((name, content))

    results = []
    for name, content in prepared:
        mime = magic.from_buffer(content, mime=True)
        storage_path = f"hosted/{bot_id}/{uuid.uuid4()}_{name}"
        await upload_file(content, storage_path, mime)

        doc = Document(
            id=str(uuid.uuid4()),
            project_id=bot_id,
            filename=name,
            storage_path=storage_path,
            file_size=len(content),
            mime_type=mime,
            status="pending",
        )
        db.add(doc)
        await db.commit()   # commit BEFORE queueing: the worker must be able to see this row

        await enqueue_ingest(
            document_id=doc.id,
            namespace_id=project.namespace_id,
            storage_path=storage_path,
            project_id=bot_id,
            user_id=user.id,
            file_bytes=content,
            filename=name,
            mime_type=mime,
        )
        results.append({"document_id": doc.id, "status": "processing"})

    return results


@router.get("/{bot_id}/config")
async def get_bot_config(
    bot_id: str,
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    project = await db.get(Project, bot_id)
    if not project or project.user_id != user.id:
        raise HTTPException(status_code=404, detail="Bot not found")
    bot = await db.scalar(select(HostedBot).where(HostedBot.project_id == bot_id))
    if not bot:
        raise HTTPException(status_code=404, detail="Bot config not found")
    return await _bot_payload(bot, project, db)


@router.put("/{bot_id}/settings")
async def update_bot_settings(
    bot_id: str,
    body: UpdateBotSettingsRequest,
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    project = await db.get(Project, bot_id)
    if not project or project.user_id != user.id:
        raise HTTPException(status_code=404, detail="Bot not found")
    bot = await db.scalar(select(HostedBot).where(HostedBot.project_id == bot_id))
    if not bot:
        raise HTTPException(status_code=404, detail="Bot not found")
    await require_bot_live(db, project)

    if body.name is not None:
        if body.name != bot.name:
            # keep the bot's 6-character code, only the name part of the link changes
            match = _SLUG_SUFFIX.search(bot.slug)
            bot.slug = _slugify(body.name, match.group(1) if match else None)
            bot.public_url = f"{settings.FRONTEND_URL}/bot/{bot.slug}"
        bot.name = body.name
        project.name = body.name
    if body.welcome_message is not None:
        bot.welcome_message = body.welcome_message
    if body.theme_color is not None:
        bot.theme_color = body.theme_color
    if body.logo_url is not None:
        bot.logo_url = body.logo_url
    if body.password is not None:
        bot.password_hash = hash_password(body.password) if body.password else None

    return await _bot_payload(bot, project, db)


@router.post("/{bot_id}/chat")
async def public_bot_chat(
    bot_id: str,
    body: PublicChatRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
):
    # bot_id can be the slug from the shared link or the real bot id
    bot = await _resolve_bot(db, bot_id)
    if not bot or not bot.is_active:
        raise HTTPException(status_code=404, detail="Bot not available")

    project = await db.get(Project, bot.project_id)
    if not project or project.deleted_at is not None or project.type not in ("hosted", "github"):
        raise HTTPException(status_code=404, detail="Bot not found")

    ip = get_client_ip(request)
    visitor = re.sub(r"[^A-Za-z0-9_-]", "", body.session_id)[:64] or "anon"
    await check_rate_limit(f"ratelimit:botvisitor:{project.id}:{visitor}", VISITOR_LIMIT, VISITOR_WINDOW, what="messages")
    await check_rate_limit(f"ratelimit:botip:{project.id}:{ip}", IP_LIMIT, IP_WINDOW, what="messages")
    await check_rate_limit(f"ratelimit:botlimit:{project.id}", BOT_LIMIT, BOT_WINDOW, what="messages")

    if bot.password_hash:
        auth = request.headers.get("Authorization", "")
        allowed = False
        if auth.startswith("Bot "):
            allowed = _bot_token_is_valid(auth[4:].strip(), project.id)
        elif auth.startswith("Bearer "):
            # the bot's owner (dashboard preview) may skip the password
            try:
                payload = decode_access_token(auth[7:].strip())
                allowed = payload.get("sub") == project.user_id
            except HTTPException:
                allowed = False
        if not allowed:
            raise HTTPException(status_code=401, detail="Bot password required")

    history = [{"role": m.role, "content": m.content} for m in body.history]
    await db.commit()  # give the DB connection back before the long answer starts
    stream, metadata = await run_query_pipeline(
        project.namespace_id, body.message, history,
        session_id=body.session_id, user_id=project.user_id,   # usage is billed to the bot's owner
        persona={"name": bot.name},
        trace_meta={"service": "hosted", "project_id": project.id},
    )
    return sse_response(stream)


@router.post("/{bot_id}/verify-password")
async def verify_bot_password(
    bot_id: str,
    body: VerifyBotPasswordRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
):
    bot = await _resolve_bot(db, bot_id)
    if not bot or not bot.is_active:
        raise HTTPException(status_code=404, detail="Bot not found")
    if not bot.password_hash:
        raise HTTPException(status_code=400, detail="Bot has no password")

    ip = get_client_ip(request)
    await check_rate_limit(f"ratelimit:botpw:{ip}:{bot.project_id}", **rate_limit("bot_password"))

    if not verify_password(body.password, bot.password_hash):
        # 403 on purpose: a 401 would trigger the axios token-refresh/logout logic
        raise HTTPException(status_code=403, detail="Incorrect password")
    return {"token": _create_bot_token(bot.project_id)}

@router.get("/{bot_id}/analytics")
async def get_bot_analytics(
    bot_id: str,
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    project = await db.get(Project, bot_id)
    if not project or project.user_id != user.id:
        raise HTTPException(status_code=404, detail="Bot not found")

    total_messages = await db.scalar(
        select(func.count(ChatLog.id)).where(
            ChatLog.namespace_id == project.namespace_id, ChatLog.role == "user"
        )
    )
    avg_score = await db.scalar(
        select(func.avg(ChatLog.retrieval_score)).where(
            ChatLog.namespace_id == project.namespace_id,
            ChatLog.retrieval_score.is_not(None),
        )
    )
    return {
        "total_messages": total_messages or 0,
        "average_retrieval_score": round(float(avg_score or 0), 3),
    }


@router.delete("/{bot_id}", status_code=204)
async def delete_bot(
    bot_id: str,
    background: BackgroundTasks,
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    project = await db.get(Project, bot_id)
    if not project or project.user_id != user.id:
        raise HTTPException(status_code=404, detail="Bot not found")
    
    if project.type == "github":
        # The knowledge belongs to the GitHub project: only remove the chatbot on top of it
        await db.execute(sql_delete(HostedBot).where(HostedBot.project_id == project.id))
        return
    project.deleted_at = datetime.now(timezone.utc)
    await db.commit()  # offline at once; the data is erased right after the response
    background.add_task(purge_project, project.id)
