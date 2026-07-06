"""Plug & Play API Service: developer-facing REST endpoint + embeddable JS widget."""
import uuid
import hashlib
import secrets
from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Header, Request
from fastapi.responses import StreamingResponse, PlainTextResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func

from app.core.db.database import get_db
from app.core.db.models import User, Project, Document, APIKey
from app.core.db.schemas import (
    CreateProjectRequest, APIProjectResponse, CreateAPIKeyRequest,
    APIKeyResponse, DeveloperChatRequest,
)
from app.core.auth.dependencies import get_current_active_user, require_plan, get_project_from_api_key
from app.core.storage.r2 import upload_file
from app.core.rag.query import run_query_pipeline
from app.core.rag.vector_store import create_collection, delete_collection
from app.middleware.rate_limit import check_rate_limit
from app.workers.jobs import enqueue_ingest
from app.config import settings, PLAN_LIMITS, ALLOWED_EXTENSIONS

router = APIRouter()
v1_router = APIRouter()  # /v1/* developer endpoints


async def _check_project_limit(user: User, db: AsyncSession):
    count = await db.scalar(
        select(func.count(Project.id)).where(
            Project.user_id == user.id,
            Project.type == "api",
            Project.deleted_at.is_(None),
        )
    )
    limit = PLAN_LIMITS[user.plan]["api_projects"]
    if limit != float("inf") and count >= limit:
        raise HTTPException(status_code=403, detail=f"Plan limit reached: max {int(limit)} API projects")


def _generate_api_key(is_public: bool = False) -> tuple[str, str, str]:
    """Returns (raw_key, key_hash, key_prefix)."""
    prefix = "pk_live_" if is_public else "sk_live_"
    raw = prefix + secrets.token_urlsafe(32)
    key_hash = hashlib.sha256(raw.encode()).hexdigest()
    key_prefix = raw[:12]
    return raw, key_hash, key_prefix


@router.post("/projects", response_model=APIProjectResponse)
async def create_project(
    body: CreateProjectRequest,
    user: User = Depends(require_plan("pro")),
    db: AsyncSession = Depends(get_db),
):
    await _check_project_limit(user, db)

    project_id = str(uuid.uuid4())
    namespace_id = f"api-{project_id}"

    project = Project(
        id=project_id,
        user_id=user.id,
        name=body.name,
        type="api",
        namespace_id=namespace_id,
        status="pending",
    )
    db.add(project)
    await db.flush()

    await create_collection(namespace_id)

    # Generate initial secret key
    raw_key, key_hash, key_prefix = _generate_api_key(is_public=False)
    api_key = APIKey(
        id=str(uuid.uuid4()),
        project_id=project_id,
        key_hash=key_hash,
        key_prefix=key_prefix,
        label="default",
        is_public=False,
    )
    db.add(api_key)

    # Generate public embed key
    pub_raw, pub_hash, pub_prefix = _generate_api_key(is_public=True)
    pub_key_record = APIKey(
        id=str(uuid.uuid4()),
        project_id=project_id,
        key_hash=pub_hash,
        key_prefix=pub_prefix,
        label="embed",
        is_public=True,
    )
    db.add(pub_key_record)
    await db.flush()

    resp = APIProjectResponse.model_validate(project)
    resp.api_key = raw_key  # shown ONCE
    return resp


@router.post("/projects/{project_id}/upload")
async def upload_project_doc(
    project_id: str,
    files: list[UploadFile] = File(...),
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    project = await db.get(Project, project_id)
    if not project or project.user_id != user.id or project.deleted_at is not None:
        raise HTTPException(status_code=404, detail="Project not found")

    max_mb = PLAN_LIMITS[user.plan]["file_size_mb"]
    results = []
    for file in files:
        content = await file.read()
        if len(content) > max_mb * 1024 * 1024:
            raise HTTPException(status_code=413, detail=f"File exceeds {max_mb}MB")

        import magic
        mime = magic.from_buffer(content, mime=True)
        storage_path = f"api/{project_id}/{uuid.uuid4()}_{file.filename}"
        await upload_file(content, storage_path, mime)

        doc = Document(
            id=str(uuid.uuid4()),
            project_id=project_id,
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
            project_id=project_id,
            user_id=user.id,
            file_bytes=content,
            filename=file.filename or "upload",
            mime_type=mime,
        )
        results.append({"document_id": doc.id, "status": "processing"})

    return results


@router.get("/projects/{project_id}/status")
async def get_project_status(
    project_id: str,
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    project = await db.get(Project, project_id)
    if not project or project.user_id != user.id:
        raise HTTPException(status_code=404, detail="Project not found")

    docs_result = await db.execute(
        select(Document).where(Document.project_id == project_id)
    )
    docs = docs_result.scalars().all()
    return {
        "project_id": project_id,
        "status": project.status,
        "documents": [
            {"id": d.id, "filename": d.filename, "status": d.status, "chunk_count": d.chunk_count}
            for d in docs
        ],
    }


@router.get("/projects/{project_id}/keys")
async def list_api_keys(
    project_id: str,
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    project = await db.get(Project, project_id)
    if not project or project.user_id != user.id:
        raise HTTPException(status_code=404, detail="Project not found")

    result = await db.execute(
        select(APIKey).where(APIKey.project_id == project_id)
    )
    keys = result.scalars().all()
    return [APIKeyResponse.model_validate(k) for k in keys]


@router.post("/projects/{project_id}/keys", response_model=APIKeyResponse)
async def create_api_key(
    project_id: str,
    body: CreateAPIKeyRequest,
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    project = await db.get(Project, project_id)
    if not project or project.user_id != user.id:
        raise HTTPException(status_code=404, detail="Project not found")

    raw_key, key_hash, key_prefix = _generate_api_key(is_public=False)
    api_key = APIKey(
        id=str(uuid.uuid4()),
        project_id=project_id,
        key_hash=key_hash,
        key_prefix=key_prefix,
        label=body.label,
        is_public=False,
    )
    db.add(api_key)
    await db.flush()

    resp = APIKeyResponse.model_validate(api_key)
    resp.key = raw_key  # shown ONCE
    return resp


@router.delete("/projects/{project_id}/keys/{key_id}", status_code=204)
async def revoke_api_key(
    project_id: str,
    key_id: str,
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    project = await db.get(Project, project_id)
    if not project or project.user_id != user.id:
        raise HTTPException(status_code=404, detail="Project not found")

    api_key = await db.get(APIKey, key_id)
    if not api_key or api_key.project_id != project_id:
        raise HTTPException(status_code=404, detail="API key not found")

    await db.delete(api_key)


@router.get("/projects/{project_id}/embed-script", response_class=PlainTextResponse)
async def get_embed_script(
    project_id: str,
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    project = await db.get(Project, project_id)
    if not project or project.user_id != user.id:
        raise HTTPException(status_code=404, detail="Project not found")

    # Get the public key
    pub_key = await db.scalar(
        select(APIKey).where(APIKey.project_id == project_id, APIKey.is_public == True)
    )
    pub_key_value = pub_key.key_prefix + "..." if pub_key else "YOUR_PUBLIC_KEY"

    script = f"""<!-- RAG Support Chat Widget -->
<script>
(function() {{
  var s = document.createElement("script");
  s.src = "{settings.CDN_URL}/widget/v1/embed.js";
  s.setAttribute("data-project-id", "{project_id}");
  s.setAttribute("data-api-key", "{pub_key_value}");
  s.setAttribute("data-position", "bottom-right");
  s.setAttribute("data-theme", "indigo");
  document.head.appendChild(s);
}})();
</script>"""
    return script


@router.delete("/projects/{project_id}", status_code=204)
async def delete_project(
    project_id: str,
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    project = await db.get(Project, project_id)
    if not project or project.user_id != user.id:
        raise HTTPException(status_code=404, detail="Project not found")

    await delete_collection(project.namespace_id)
    project.deleted_at = datetime.now(timezone.utc)


# ── Developer chat endpoint (/v1/chat/{projectId}) ─────────────────────────────

@v1_router.post("/chat/{project_id}")
async def developer_chat(
    project_id: str,
    body: DeveloperChatRequest,
    request: Request,
    project: Project = Depends(get_project_from_api_key),
    db: AsyncSession = Depends(get_db),
):
    if project.id != project_id:
        raise HTTPException(status_code=403, detail="API key does not belong to this project")

    # Rate limit by project
    user = await db.get(User, project.user_id)
    rate_limit = 60 if user and user.plan == "pro" else 600
    await check_rate_limit(f"ratelimit:api:{project_id}", limit=rate_limit, window_seconds=60)

    history = [{"role": m.role, "content": m.content} for m in body.history]
    stream, metadata = await run_query_pipeline(project.namespace_id, body.message, history)

    async def event_stream():
        async for token in stream:
            yield f"data: {token}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
