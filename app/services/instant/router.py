"""Instant Chat: ephemeral RAG sessions, no auth required."""
import uuid
import json
from datetime import datetime, timezone, timedelta
from fastapi import APIRouter, UploadFile, File, HTTPException, Request
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession
from fastapi import Depends

from app.core.db.database import get_db
from app.core.db.models import Project, Document
from app.core.db.schemas import InstantChatRequest
from app.core.storage.r2 import upload_file
from app.core.redis_client import get_redis
from app.core.rag.query import run_query_pipeline
from app.middleware.rate_limit import rate_limit_by_ip
from app.workers.jobs import enqueue_ingest, enqueue_cleanup
from app.config import PLAN_LIMITS, ALLOWED_EXTENSIONS

from app.core.auth.jwt import decode_access_token
from app.core.rag.sse import sse_response
from app.middleware.rate_limit import rate_limit_by_ip, check_rate_limit, get_client_ip

from app.config import settings, PLAN_LIMITS, ALLOWED_EXTENSIONS, rate_limit
SESSION_TTL = settings.INSTANT_SESSION_TTL_SECONDS

router = APIRouter()

SESSION_TTL = 7200  # 2 hours
MAX_FILE_SIZE = PLAN_LIMITS["free"]["file_size_mb"] * 1024 * 1024

def _optional_user_id(request: Request) -> str | None:
    """If a logged-in user starts an instant session, remember who, so usage shows on their dashboard."""
    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        return None
    try:
        return decode_access_token(auth[7:].strip()).get("sub")
    except HTTPException:
        return None


@router.post("/upload")
async def upload_files(
    request: Request,
    files: list[UploadFile] = File(...),
    db: AsyncSession = Depends(get_db),
):
    rate_limit_by_ip(request, "upload", **rate_limit("instant_upload"))

    if len(files) > 1:
        raise HTTPException(status_code=400, detail="Free tier allows 1 file per session")

    file = files[0]
    content = await file.read()

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail=f"File exceeds 5MB limit")

    import magic
    mime = magic.from_buffer(content, mime=True)
    ext = "." + (file.filename or "").rsplit(".", 1)[-1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")

    user_id = _optional_user_id(request)
    session_id = str(uuid.uuid4())
    namespace_id = f"instant-{session_id}"

    project = Project(
        id=str(uuid.uuid4()),
        user_id=None,
        name=f"Instant Session {session_id[:8]}",
        type="instant",
        namespace_id=namespace_id,
        status="processing",
        expires_at=datetime.now(timezone.utc) + timedelta(seconds=SESSION_TTL),
    )
    db.add(project)
    await db.flush()

    storage_path = f"instant/{session_id}/{uuid.uuid4()}_{file.filename}"
    await upload_file(content, storage_path, mime)

    doc = Document(
        id=str(uuid.uuid4()),
        project_id=project.id,
        filename=file.filename or "upload",
        storage_path=storage_path,
        file_size=len(content),
        mime_type=mime,
        status="pending",
    )
    db.add(doc)
    await db.commit() 

    # Store session in Redis
    redis = await get_redis()
    await redis.set(
        f"session:{session_id}",
        json.dumps({
            "namespace_id": namespace_id,
            "project_id": project.id,
            "document_id": doc.id,
            "user_id": user_id, 
            "created_at": datetime.now(timezone.utc).isoformat(),
        }),
        ex=SESSION_TTL,
    )

    await enqueue_ingest(
        document_id=doc.id,
        namespace_id=namespace_id,
        storage_path=storage_path,
        project_id=project.id,
        user_id=None,
        file_bytes=content,
        filename=file.filename or "upload",
        mime_type=mime,
    )

    return {"session_id": session_id, "status": "processing"}


@router.get("/session/{session_id}/status")
async def get_session_status(session_id: str, db: AsyncSession = Depends(get_db)):
    redis = await get_redis()
    session_data = await redis.get(f"session:{session_id}")
    if not session_data:
        raise HTTPException(status_code=404, detail="Session not found or expired")

    data = json.loads(session_data)
    project = await db.get(Project, data["project_id"])
    if not project:
        raise HTTPException(status_code=404, detail="Session data not found")

    progress_raw = await redis.get(f"progress:{data['document_id']}")
    progress = json.loads(progress_raw) if progress_raw else {}

    return {
        "session_id": session_id,
        "status": project.status,
        "stage": progress.get("stage"),
        "progress_pct": progress.get("pct"),
    }


# ── Chat limits (tune as needed) ─────────────────────────────────────────────
BURST_LIMIT, BURST_WINDOW = 8, 30          # a human can't realistically type faster than this
SESSION_LIMIT, SESSION_WINDOW = 60, 600    # sustained use per session
IP_LIMIT, IP_WINDOW = 200, 3600            # per IP per hour (high enough for offices / shared mobile IPs)


@router.post("/chat")
async def instant_chat(body: InstantChatRequest, request: Request):
    redis = await get_redis()
    session_data = await redis.get(f"session:{body.session_id}")
    if not session_data:
        raise HTTPException(status_code=404, detail="Session not found or expired")

    sid = body.session_id
    await check_rate_limit(f"ratelimit:instant:burst:{sid}", BURST_LIMIT, BURST_WINDOW, what="messages")
    await check_rate_limit(f"ratelimit:instant:session:{sid}", SESSION_LIMIT, SESSION_WINDOW, what="messages")
    await check_rate_limit(f"ratelimit:instant:ip:{get_client_ip(request)}", IP_LIMIT, IP_WINDOW, what="messages")

    # Extend TTL on active chat (only after the limits passed, so spam can't keep a session alive)
    await redis.expire(f"session:{body.session_id}", SESSION_TTL)

    data = json.loads(session_data)
    history = [{"role": m.role, "content": m.content} for m in body.history]
    stream, metadata = await run_query_pipeline(
        data["namespace_id"], body.message, history,
        session_id=body.session_id, user_id=data.get("user_id"),
        trace_meta={"service": "instant", "project_id": data.get("project_id")},
    )
    return sse_response(stream)


@router.delete("/session/{session_id}", status_code=204)
async def delete_session(session_id: str, db: AsyncSession = Depends(get_db)):
    redis = await get_redis()
    session_data = await redis.get(f"session:{session_id}")
    if not session_data:
        return

    data = json.loads(session_data)
    await enqueue_cleanup(
        session_id=session_id,
        namespace_id=data["namespace_id"],
        project_id=data["project_id"],
        storage_paths=[],
    )
    await redis.delete(f"session:{session_id}")