"""Hosted Chatbot: permanent, shareable chatbots for businesses."""
import uuid
import re
import secrets
from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Request
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func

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

router = APIRouter()


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return f"{slug}-{secrets.token_hex(3)}"


async def _check_bot_limit(user: User, db: AsyncSession):
    count = await db.scalar(
        select(func.count(HostedBot.id))
        .join(Project, HostedBot.project_id == Project.id)
        .where(Project.user_id == user.id, Project.deleted_at.is_(None))
    )
    limit = PLAN_LIMITS[user.plan]["hosted_bots"]
    if limit != float("inf") and count >= limit:
        raise HTTPException(status_code=403, detail=f"Plan limit reached: max {int(limit)} hosted bots")


@router.post("/create")
async def create_bot(
    body: CreateBotRequest,
    user: User = Depends(require_plan("pro")),
    db: AsyncSession = Depends(get_db),
):
    await _check_bot_limit(user, db)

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


@router.post("/{bot_id}/upload")
async def upload_bot_doc(
    bot_id: str,
    files: list[UploadFile] = File(...),
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    project = await db.get(Project, bot_id)
    if not project or project.user_id != user.id or project.deleted_at is not None:
        raise HTTPException(status_code=404, detail="Bot not found")

    max_mb = PLAN_LIMITS[user.plan]["file_size_mb"]
    results = []
    for file in files:
        content = await file.read()
        if len(content) > max_mb * 1024 * 1024:
            raise HTTPException(status_code=413, detail=f"File {file.filename} exceeds {max_mb}MB limit")

        import magic
        mime = magic.from_buffer(content, mime=True)
        storage_path = f"hosted/{bot_id}/{uuid.uuid4()}_{file.filename}"
        await upload_file(content, storage_path, mime)

        doc = Document(
            id=str(uuid.uuid4()),
            project_id=bot_id,
            filename=file.filename or "upload",
            storage_path=storage_path,
            file_size=len(content),
            mime_type=mime,
            status="pending",
        )
        db.add(doc)
        await db.flush()

        await enqueue_ingest(
            document_id=doc.id,
            namespace_id=project.namespace_id,
            storage_path=storage_path,
            project_id=bot_id,
            user_id=user.id,
            file_bytes=content,
            filename=file.filename or "upload",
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
    return BotResponse.model_validate(bot)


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

    if body.name is not None:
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

    return BotResponse.model_validate(bot)


@router.post("/{bot_id}/chat")
async def public_bot_chat(
    bot_id: str,
    body: PublicChatRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
):
    ip = request.client.host if request.client else "unknown"
    await check_rate_limit(f"ratelimit:botchat:{ip}:{bot_id}", limit=20, window_seconds=600)
    await check_rate_limit(f"ratelimit:botlimit:{bot_id}", limit=500, window_seconds=60)

    project = await db.get(Project, bot_id)
    if not project or project.deleted_at is not None or project.type != "hosted":
        raise HTTPException(status_code=404, detail="Bot not found")

    bot = await db.scalar(select(HostedBot).where(HostedBot.project_id == bot_id))
    if not bot or not bot.is_active:
        raise HTTPException(status_code=404, detail="Bot not available")

    if bot.password_hash:
        # Check for bot password token in Authorization header
        auth = request.headers.get("Authorization", "")
        if not auth.startswith("Bot "):
            raise HTTPException(status_code=401, detail="Bot password required")

    history = [{"role": m.role, "content": m.content} for m in body.history]
    stream, metadata = await run_query_pipeline(project.namespace_id, body.message, history)

    async def event_stream():
        async for token in stream:
            yield f"data: {token}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.post("/{bot_id}/verify-password")
async def verify_bot_password(bot_id: str, body: VerifyBotPasswordRequest, db: AsyncSession = Depends(get_db)):
    bot = await db.scalar(select(HostedBot).where(HostedBot.project_id == bot_id))
    if not bot or not bot.password_hash:
        raise HTTPException(status_code=400, detail="Bot has no password")
    if not verify_password(body.password, bot.password_hash):
        raise HTTPException(status_code=401, detail="Incorrect password")
    token = create_access_token(bot_id, bot_id, "free", True)
    return {"token": token}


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
        select(func.count(ChatLog.id)).where(ChatLog.namespace_id == project.namespace_id)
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
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    project = await db.get(Project, bot_id)
    if not project or project.user_id != user.id:
        raise HTTPException(status_code=404, detail="Bot not found")

    await delete_collection(project.namespace_id)
    project.deleted_at = datetime.now(timezone.utc)
