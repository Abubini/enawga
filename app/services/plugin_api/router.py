"""Plug & Play API Service: developer-facing REST endpoint + embeddable JS widget."""
import re
import uuid
import hmac
import base64
import hashlib
import secrets
import json

from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Header, Request, BackgroundTasks
from fastapi.responses import StreamingResponse, PlainTextResponse, Response
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func

from app.core.db.database import get_db
from app.core.db.models import User, Project, Document, APIKey, GitHubDocFile
from app.core.db.schemas import (
    CreateProjectRequest, APIProjectResponse, CreateAPIKeyRequest,
    APIKeyResponse, DeveloperChatRequest, DocumentResponse,
)
from app.core.auth.dependencies import get_current_active_user, require_plan, get_project_from_api_key
from app.core.storage.r2 import upload_file
from app.core.rag.query import run_query_pipeline
from app.core.rag.vector_store import create_collection, delete_collection
from app.middleware.rate_limit import check_rate_limit
from app.workers.jobs import enqueue_ingest
from app.config import settings, PLAN_LIMITS, ALLOWED_EXTENSIONS, rate_limit

from app.core.rag.sse import sse_response

from app.middleware.rate_limit import check_rate_limit, get_client_ip
from app.services.plugin_api.widget import WIDGET_JS


from app.core.redis_client import get_redis
from app.core.cleanup import delete_document_data

from app.core.github_source import get_owned_github_repo, github_source_info, project_has_api
from sqlalchemy import delete as sql_delete

from app.core import observability as obs

from app.core.entitlements import require_api_live, require_project_live
from app.core.project_cleanup import purge_project

MAX_FILES_PER_REQUEST = settings.MAX_FILES_PER_REQUEST

router = APIRouter()
v1_router = APIRouter()  # /v1/* developer endpoints


async def _check_project_limit(user: User, db: AsyncSession):
    # API-type projects + GitHub projects that have the Plug & Play API enabled
    own = await db.scalar(
        select(func.count(Project.id)).where(
            Project.user_id == user.id,
            Project.type == "api",
            Project.deleted_at.is_(None),
        )
    )
    from_github = await db.scalar(
        select(func.count(func.distinct(Project.id)))
        .join(APIKey, APIKey.project_id == Project.id)
        .where(
            Project.user_id == user.id,
            Project.type == "github",
            Project.deleted_at.is_(None),
            APIKey.is_public.is_(True),
        )
    )
    count = (own or 0) + (from_github or 0)
    limit = PLAN_LIMITS[user.plan]["api_projects"]
    if limit != float("inf") and count >= limit:
        raise HTTPException(status_code=403, detail=f"Plan limit reached: max {int(limit)} API projects")


async def detach_api_keys(db: AsyncSession, project_id: str) -> None:
    await db.execute(sql_delete(APIKey).where(APIKey.project_id == project_id))


async def _require_api_enabled(project: Project, db: AsyncSession) -> None:
    """A GitHub project only has API keys once the Plug & Play API was enabled on it."""
    if project.type == "github" and not await project_has_api(db, project.id):
        raise HTTPException(status_code=404, detail="Plug & Play API is not enabled for this project")


def _generate_api_key(is_public: bool = False) -> tuple[str, str, str]:
    """Returns (raw_key, key_hash, key_prefix)."""
    prefix = "pk_live_" if is_public else "sk_live_"
    raw = prefix + secrets.token_urlsafe(32)
    key_hash = hashlib.sha256(raw.encode()).hexdigest()
    key_prefix = raw[:12]
    return raw, key_hash, key_prefix

# ── Public embed key ──────────────────────────────────────────────────────────
# The public key is safe to show in a website's HTML, so (unlike secret keys) it is derived from the
# server secret and can be displayed again at any time. Only its hash is stored, as for every key.
_PUBLIC_LABEL = re.compile(r"^embed-v(\d+)$")


def _derive_public_key(project_id: str, version: int) -> str:
    digest = hmac.new(
        settings.SECRET_KEY.encode(), f"public-embed-key:{project_id}:{version}".encode(), hashlib.sha256
    ).digest()
    return "pk_live_" + base64.urlsafe_b64encode(digest).decode().rstrip("=")


async def _ensure_public_key(project_id: str, db: AsyncSession, rotate: bool = False) -> str:
    """Return the project's public key, creating it (or rotating it) if needed. Heals old projects too."""
    result = await db.execute(
        select(APIKey).where(APIKey.project_id == project_id, APIKey.is_public.is_(True))
    )
    current_version = 0
    current_row = None
    for row in result.scalars().all():
        match = _PUBLIC_LABEL.match(row.label or "")
        if not match:
            await db.delete(row)  # legacy random public key: its value was never retrievable
            continue
        version = int(match.group(1))
        expected_hash = hashlib.sha256(_derive_public_key(project_id, version).encode()).hexdigest()
        if expected_hash == row.key_hash and version >= current_version:
            if current_row is not None:
                await db.delete(current_row)
            current_version, current_row = version, row
        else:
            await db.delete(row)

    if current_row is not None and not rotate:
        return _derive_public_key(project_id, current_version)
    if current_row is not None:
        await db.delete(current_row)

    new_version = current_version + 1
    raw = _derive_public_key(project_id, new_version)
    db.add(APIKey(
        id=str(uuid.uuid4()),
        project_id=project_id,
        key_hash=hashlib.sha256(raw.encode()).hexdigest(),
        key_prefix=raw[:12],
        label=f"embed-v{new_version}",
        is_public=True,
    ))
    await db.flush()
    return raw


# ── Secret-key (server-to-server) access ──────────────────────────────────────
MAX_FILES_PER_REQUEST = 10


async def get_project_from_secret_key(
    request: Request,
    x_api_key: str = Header(...),
    db: AsyncSession = Depends(get_db),
) -> Project:
    """
    For the management endpoints (upload / list / delete documents, project info).
    Only SECRET keys work, and never from a browser - a secret key in a web page is a leaked key.
    """
    if request.headers.get("origin"):
        raise HTTPException(
            status_code=403,
            detail="Secret keys must never be used in a browser. Call this endpoint from your own server.",
        )
    key_hash = hashlib.sha256(x_api_key.encode()).hexdigest()
    api_key = await db.scalar(select(APIKey).where(APIKey.key_hash == key_hash))
    if not api_key:
        raise HTTPException(status_code=401, detail="Invalid API key")
    if api_key.is_public:
        raise HTTPException(
            status_code=403,
            detail="This endpoint needs a secret key (sk_live_...). Public keys can only be used for chat.",
        )
    project = await db.get(Project, api_key.project_id)
    if not project or project.deleted_at is not None or project.type not in ("api", "github"):
        raise HTTPException(status_code=404, detail="Project not found")
    
    require_api_live(project)
    if not owner or owner.plan == "free":
        raise HTTPException(status_code=403, detail="This project's subscription is not active")

    api_key.last_used_at = datetime.now(timezone.utc)
    await check_rate_limit(f"ratelimit:apimgmt:{project.id}", **rate_limit("api_management"), what="requests")
    return project


def _safe_filename(name: str | None) -> str:
    name = (name or "upload").replace("\\", "/").rsplit("/", 1)[-1]
    name = re.sub(r"[^A-Za-z0-9._ -]", "_", name).strip() or "upload"
    return name[-150:]

def _upload_inputs(inputs: dict) -> dict:
    project, user, files = inputs.get("project"), inputs.get("user"), inputs.get("files") or []
    return {
        "project_id": getattr(project, "id", None), "user_id": getattr(user, "id", None),
        "plan": getattr(user, "plan", None), "files": [getattr(f, "filename", None) for f in files],
    }

@obs.traced("upload_documents", root=True, project=obs.PROJECT_INGEST, tags=["upload", "api"], process_inputs=_upload_inputs)
async def _ingest_uploads(project: Project, user: User, files: list[UploadFile], db: AsyncSession) -> list[dict]:
    """Validate, store and queue documents. Shared by the dashboard upload and the secret-key API."""
    import magic
    if project.type == "github":
        raise HTTPException(
            status_code=400,
            detail="This project's knowledge comes from a GitHub repository. Update the docs in the repo (or re-sync) instead of uploading files.",
        )

    if not files:
        raise HTTPException(status_code=400, detail="No files were uploaded.")
    if len(files) > MAX_FILES_PER_REQUEST:
        raise HTTPException(status_code=400, detail=f"Upload at most {MAX_FILES_PER_REQUEST} files per request.")

    limits = PLAN_LIMITS[user.plan]
    max_bytes = limits["file_size_mb"] * 1024 * 1024

    existing = await db.scalar(select(func.count(Document.id)).where(Document.project_id == project.id))
    max_docs = limits["docs_per_project"]
    if max_docs != float("inf") and existing + len(files) > max_docs:
        raise HTTPException(
            status_code=403,
            detail=f"Plan limit reached: max {int(max_docs)} documents per project (this project has {existing}).",
        )

    # Validate the whole batch first so a bad file doesn't leave half the batch uploaded
    prepared = []
    for upload in files:
        name = _safe_filename(upload.filename)
        ext = ("." + name.rsplit(".", 1)[-1].lower()) if "." in name else ""
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{ext or name}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
            )
        content = await upload.read()
        if not content:
            raise HTTPException(status_code=400, detail=f"'{name}' is empty.")
        if len(content) > max_bytes:
            raise HTTPException(status_code=413, detail=f"'{name}' exceeds the {limits['file_size_mb']}MB limit.")
        prepared.append((name, content, magic.from_buffer(content, mime=True)))

    results = []
    for name, content, mime in prepared:
        storage_path = f"api/{project.id}/{uuid.uuid4()}_{name}"
        await upload_file(content, storage_path, mime)

        doc = Document(
            id=str(uuid.uuid4()),
            project_id=project.id,
            filename=name,
            storage_path=storage_path,
            file_size=len(content),
            mime_type=mime,
            status="pending",
        )
        db.add(doc)
        await db.commit()  # the worker must be able to see the row before it picks up the job

        await enqueue_ingest(
            document_id=doc.id,
            namespace_id=project.namespace_id,
            storage_path=storage_path,
            project_id=project.id,
            user_id=project.user_id,
            file_bytes=content,
            filename=name,
            mime_type=mime,
        )
        results.append({"document_id": doc.id, "filename": name, "status": "processing"})
    return results

async def _enable_api_on_github(body: CreateProjectRequest, user: User, db: AsyncSession) -> APIProjectResponse:
    """Publish a connected GitHub repo as a Plug & Play API: same project, new keys. No new project is created."""
    repo, project = await get_owned_github_repo(db, user, body.github_repo_id)
    await require_project_live(db, user, project)
    project.api_active = True
    if await project_has_api(db, project.id):
        raise HTTPException(status_code=409, detail="The Plug & Play API is already enabled for this repository.")

    raw_key, key_hash, key_prefix = _generate_api_key(is_public=False)
    db.add(APIKey(
        id=str(uuid.uuid4()), project_id=project.id, key_hash=key_hash,
        key_prefix=key_prefix, label="default", is_public=False,
    ))
    await db.flush()
    await _ensure_public_key(project.id, db)
    await db.flush()

    resp = APIProjectResponse.model_validate(project)
    resp.api_key = raw_key  # shown ONCE
    return resp

@router.post("/projects", response_model=APIProjectResponse)
async def create_project(
    body: CreateProjectRequest,
    user: User = Depends(require_plan("pro")),
    db: AsyncSession = Depends(get_db),
):
    await _check_project_limit(user, db)
    if body.github_repo_id:
        return await _enable_api_on_github(body, user, db)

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
    await db.flush()
    await _ensure_public_key(project_id, db)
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
    await require_project_live(db, user, project)
    return await _ingest_uploads(project, user, files, db)


@router.get("/projects/{project_id}/status")
async def get_project_status(
    project_id: str,
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    project = await db.get(Project, project_id)
    if not project or project.user_id != user.id:
        raise HTTPException(status_code=404, detail="Project not found")

    source = await github_source_info(db, project)
    if source:
        files = (await db.execute(
            select(GitHubDocFile).where(GitHubDocFile.repo_id == source["repo_id"]).order_by(GitHubDocFile.file_path)
        )).scalars().all()
        documents = [
            {"id": f.id, "filename": f.file_path, "status": "done", "chunk_count": f.chunk_count} for f in files
        ]
    else:
        docs = (await db.execute(select(Document).where(Document.project_id == project_id))).scalars().all()
        documents = [
            {"id": d.id, "filename": d.filename, "status": d.status, "chunk_count": d.chunk_count} for d in docs
        ]
    return {
        "project_id": project_id,
        "status": project.status,
        "source": source,
        "documents": documents,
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
    
    await _require_api_enabled(project, db)

    await _ensure_public_key(project_id, db)

    result = await db.execute(
        select(APIKey)
        .where(APIKey.project_id == project_id)
        .order_by(APIKey.created_at)
        .execution_options(populate_existing=True)
    )
    out = []
    for k in result.scalars().all():
        item = APIKeyResponse.model_validate(k)
        if k.is_public:
            match = _PUBLIC_LABEL.match(k.label or "")
            if match:
                item.key = _derive_public_key(project_id, int(match.group(1)))  # public keys are not secret
        out.append(item)
    return out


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
    
    await _require_api_enabled(project, db)
    require_api_live(project)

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
    if api_key.is_public:
        raise HTTPException(status_code=400, detail="The public key can't be revoked. Use Rotate to replace it.")

    await db.delete(api_key)

@router.post("/projects/{project_id}/keys/public/rotate")
async def rotate_public_key(
    project_id: str,
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    project = await db.get(Project, project_id)
    if not project or project.user_id != user.id:
        raise HTTPException(status_code=404, detail="Project not found")
    require_api_live(project)
    return {"key": await _ensure_public_key(project_id, db, rotate=True)}

@router.get("/projects/{project_id}/embed-script", response_class=PlainTextResponse)
async def get_embed_script(
    project_id: str,
    request: Request,
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    project = await db.get(Project, project_id)
    if not project or project.user_id != user.id:
        raise HTTPException(status_code=404, detail="Project not found")
    
    await _require_api_enabled(project, db)
    require_api_live(project)

    public_key = await _ensure_public_key(project_id, db)
    api_url = (getattr(settings, "PUBLIC_API_URL", "") or str(request.base_url)).rstrip("/")

    return (
        "<!-- Enawga chat widget -->\n"
        "<script\n"
        f'  src="{api_url}/v1/widget.js"\n'
        f'  data-project-id="{project_id}"\n'
        f'  data-api-key="{public_key}"\n'
        '  data-title="Support"\n'
        '  data-welcome="Hi! Ask me anything."\n'
        '  data-color="#4F46E5"\n'
        '  data-position="bottom-right"></script>'
    )


@router.delete("/projects/{project_id}", status_code=204)
async def delete_project(
    project_id: str,
    background: BackgroundTasks,
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    project = await db.get(Project, project_id)
    if not project or project.user_id != user.id:
        raise HTTPException(status_code=404, detail="Project not found")
    if project.type == "github":
        # The knowledge belongs to the GitHub project: only switch the API off (remove its keys)
        await detach_api_keys(db, project.id)
        return
    project.deleted_at = datetime.now(timezone.utc)
    await db.commit()  # offline at once; the data is erased right after the response
    background.add_task(purge_project, project.id)


# ── Developer chat endpoint (/v1/chat/{projectId}) ─────────────────────────────
# ── Secret-key management API (/v1/project, /v1/documents) ────────────────────

async def _get_project_document(db: AsyncSession, project: Project, document_id: str) -> Document:
    doc = await db.get(Document, document_id)
    if not doc or doc.project_id != project.id:
        raise HTTPException(status_code=404, detail="Document not found")
    return doc


@v1_router.get("/project")
async def v1_get_project(
    project: Project = Depends(get_project_from_secret_key),
    db: AsyncSession = Depends(get_db),
):
    rows = (await db.execute(
        select(Document.status, func.count(Document.id))
        .where(Document.project_id == project.id)
        .group_by(Document.status)
    )).all()
    by_status = {status: count for status, count in rows}
    return {
        "id": project.id,
        "name": project.name,
        "status": project.status,
        "created_at": project.created_at,
        "source": await github_source_info(db, project),
        "documents": {"total": sum(by_status.values()), "by_status": by_status},
    }


@v1_router.get("/documents", response_model=list[DocumentResponse])
async def v1_list_documents(
    project: Project = Depends(get_project_from_secret_key),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Document).where(Document.project_id == project.id).order_by(Document.created_at.desc())
    )
    return [DocumentResponse.model_validate(d) for d in result.scalars().all()]


@v1_router.post("/documents")
async def v1_upload_documents(
    files: list[UploadFile] = File(...),
    project: Project = Depends(get_project_from_secret_key),
    db: AsyncSession = Depends(get_db),
):
    await check_rate_limit(f"ratelimit:apiupload:{project.id}", **rate_limit("api_upload"), what="uploads")
    user = await db.get(User, project.user_id)
    return await _ingest_uploads(project, user, files, db)


@v1_router.get("/documents/{document_id}")
async def v1_get_document(
    document_id: str,
    project: Project = Depends(get_project_from_secret_key),
    db: AsyncSession = Depends(get_db),
):
    doc = await _get_project_document(db, project, document_id)
    redis = await get_redis()
    progress_raw = await redis.get(f"progress:{doc.id}")
    progress = json.loads(progress_raw) if progress_raw else {}
    data = DocumentResponse.model_validate(doc).model_dump(mode="json")
    data["stage"] = progress.get("stage")
    data["progress_pct"] = progress.get("pct")
    return data


@v1_router.delete("/documents/{document_id}", status_code=204)
async def v1_delete_document(
    document_id: str,
    project: Project = Depends(get_project_from_secret_key),
    db: AsyncSession = Depends(get_db),
):
    doc = await _get_project_document(db, project, document_id)
    if doc.status == "processing":
        raise HTTPException(status_code=409, detail="This document is still being processed. Try again once it has finished.")
    await delete_document_data(project.namespace_id, doc.id, doc.storage_path)
    await db.delete(doc)

@v1_router.get("/widget.js")
async def widget_script():
    return Response(
        content=WIDGET_JS,
        media_type="application/javascript",
        headers={"Cache-Control": "public, max-age=300"},
    )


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

    # Browser traffic (public key): limit each visitor and each IP so one person can't use up the quota.
    # Server-to-server traffic (secret key) only has the project-wide ceiling below.
    if request.headers.get("x-api-key", "").startswith("pk_"):
        visitor = re.sub(r"[^A-Za-z0-9_-]", "", body.session_id)[:64] or "anon"
        await check_rate_limit(f"ratelimit:apivisitor:{project_id}:{visitor}", 40, 600, what="messages")
        await check_rate_limit(f"ratelimit:apiip:{project_id}:{get_client_ip(request)}", 150, 600, what="messages")

    user = await db.get(User, project.user_id)
    project_limit = 600 if user and user.plan == "enterprise" else 300   # requests per minute, whole project
    await check_rate_limit(f"ratelimit:api:{project_id}", limit=project_limit, window_seconds=60, what="requests")

    history = [{"role": m.role, "content": m.content} for m in body.history]
    await db.commit()  # give the DB connection back before the long answer starts
    stream, metadata = await run_query_pipeline(
        project.namespace_id, body.message, history,
        session_id=body.session_id, user_id=project.user_id,
        trace_meta={
            "service": "plugin_api", "project_id": project_id,
            "key_type": "public" if request.headers.get("x-api-key", "").startswith("pk_") else "secret",
        },
    )
    return sse_response(stream)
