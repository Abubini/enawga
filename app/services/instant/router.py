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

router = APIRouter()

SESSION_TTL = 7200  # 2 hours
MAX_FILE_SIZE = PLAN_LIMITS["free"]["file_size_mb"] * 1024 * 1024


@router.post("/upload")
async def upload_files(
    request: Request,
    files: list[UploadFile] = File(...),
    db: AsyncSession = Depends(get_db),
):
    await rate_limit_by_ip(request, "upload", limit=50, window_seconds=3600)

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

    session_id = str(uuid.uuid4())
    namespace_id = f"instant-{session_id}"

    project = Project(
        id=str(uuid.uuid4()),
        user_id=None,
        name=f"Instant Session {session_id[:8]}",
        type="instant",
        namespace_id=namespace_id,
        status="processing",
        expires_at=datetime.now(timezone.utc) + timedelta(hours=2),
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
    await db.flush()

    # Store session in Redis
    redis = await get_redis()
    await redis.set(
        f"session:{session_id}",
        json.dumps({
            "namespace_id": namespace_id,
            "project_id": project.id,
            "document_id": doc.id,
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


@router.post("/chat")
async def instant_chat(body: InstantChatRequest):
    redis = await get_redis()
    session_data = await redis.get(f"session:{body.session_id}")
    if not session_data:
        raise HTTPException(status_code=404, detail="Session not found or expired")

    # Extend TTL on active chat
    await redis.expire(f"session:{body.session_id}", SESSION_TTL)

    data = json.loads(session_data)
    namespace_id = data["namespace_id"]

    history = [{"role": m.role, "content": m.content} for m in body.history]
    stream, metadata = await run_query_pipeline(namespace_id, body.message, history)

    async def event_stream():
        async for token in stream:
            yield f"data: {token}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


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