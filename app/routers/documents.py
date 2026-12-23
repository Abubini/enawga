"""Document management router: status, delete, re-ingest."""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.core.db.database import get_db
from app.core.db.models import User, Document, Project
from app.core.db.schemas import DocumentResponse
from app.core.auth.dependencies import get_current_active_user
from app.core.rag.vector_store import delete_points, count_points
from app.core.storage.r2 import delete_files

from app.core.cleanup import delete_document_data

from app.core.entitlements import require_project_live

import json

router = APIRouter()


@router.get("/projects/{project_id}/documents", response_model=list[DocumentResponse])
async def list_documents(
    project_id: str,
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    project = await db.get(Project, project_id)
    if not project or project.user_id != user.id:
        raise HTTPException(status_code=404, detail="Project not found")

    result = await db.execute(
        select(Document).where(Document.project_id == project_id).order_by(Document.created_at.desc())
    )
    return [DocumentResponse.model_validate(d) for d in result.scalars().all()]


@router.get("/documents/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: str,
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    doc = await db.get(Document, document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    project = await db.get(Project, doc.project_id)
    if not project or project.user_id != user.id:
        raise HTTPException(status_code=403, detail="Access denied")

    return DocumentResponse.model_validate(doc)


@router.get("/documents/{document_id}/status")
async def get_document_status(
    document_id: str,
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    from app.core.redis_client import get_redis
    import json

    doc = await db.get(Document, document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    project = await db.get(Project, doc.project_id)
    if not project or project.user_id != user.id:
        raise HTTPException(status_code=403, detail="Access denied")

    redis = await get_redis()
    progress_raw = await redis.get(f"progress:{document_id}")
    progress = json.loads(progress_raw) if progress_raw else {}

    return {
        "document_id": document_id,
        "status": doc.status,
        "chunk_count": doc.chunk_count,
        "error_message": doc.error_message,
        "stage": progress.get("stage"),
        "progress_pct": progress.get("pct"),
    }


@router.delete("/documents/{document_id}", status_code=204)
async def delete_document(
    document_id: str,
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    doc = await db.get(Document, document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    project = await db.get(Project, doc.project_id)
    if not project or project.user_id != user.id:
        raise HTTPException(status_code=403, detail="Access denied")
    await require_project_live(db, user, project)

    # Delete from storage
    if doc.status == "processing":
        raise HTTPException(status_code=409, detail="This document is still being processed. Try again once it has finished.")

    await delete_document_data(project.namespace_id, doc.id, doc.storage_path)
    await db.delete(doc)


@router.post("/documents/{document_id}/re-ingest")
async def re_ingest_document(
    document_id: str,
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    doc = await db.get(Document, document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    project = await db.get(Project, doc.project_id)
    if not project or project.user_id != user.id:
        raise HTTPException(status_code=403, detail="Access denied")
    await require_project_live(db, user, project)

    if doc.status == "processing":
        raise HTTPException(status_code=409, detail="Document is already being processed")

    from app.core.storage.r2 import download_file
    from app.workers.jobs import enqueue_ingest

    file_bytes = await download_file(doc.storage_path)

    doc.status = "pending"
    doc.error_message = None
    await db.commit()   # commit BEFORE queueing, so a fast worker's result isn't overwritten afterwards

    await enqueue_ingest(
        document_id=doc.id,
        namespace_id=project.namespace_id,
        storage_path=doc.storage_path,
        project_id=project.id,
        user_id=user.id,
        file_bytes=file_bytes,
        filename=doc.filename,
        mime_type=doc.mime_type,
    )

    return {"message": "Re-ingestion queued", "document_id": document_id}

@router.get("/projects/{project_id}/index-health")
async def index_health(
    project_id: str,
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    """What is REALLY searchable for this project: per document, chunks in the database vs. in the vector index."""
    from app.core.redis_client import get_redis

    project = await db.get(Project, project_id)
    if not project or project.user_id != user.id:
        raise HTTPException(status_code=404, detail="Project not found")

    docs = (await db.execute(
        select(Document).where(Document.project_id == project_id).order_by(Document.created_at)
    )).scalars().all()

    namespace = project.namespace_id
    vectors_total = await count_points(namespace)
    raw = await (await get_redis()).get(f"bm25:{namespace}")
    try:
        keyword_total = len(json.loads(raw)) if raw else 0
    except Exception:
        keyword_total = None

    report = []
    for d in docs:
        in_index = await count_points(namespace, d.id)
        problem = None
        if d.status in ("pending", "processing"):
            problem = f"Still {d.status} (never finished?)"
        elif d.status == "failed":
            problem = d.error_message or "Failed"
        elif not in_index:
            problem = "Marked done but has NO chunks in the search index"
        elif in_index != (d.chunk_count or 0):
            problem = "Chunk count differs from the search index"
        report.append({
            "document_id": d.id, "filename": d.filename, "status": d.status,
            "chunks_recorded": d.chunk_count, "chunks_in_vector_index": in_index, "problem": problem,
        })

    return {
        "namespace": namespace,
        "vectors_in_index": vectors_total,
        "keyword_index_chunks": keyword_total,
        "keyword_matches_vectors": vectors_total == keyword_total,
        "documents": report,
        "all_documents_searchable": bool(report) and all(r["problem"] is None for r in report),
    }



@router.get("/projects/{project_id}/search-test")
async def search_test(
    project_id: str,
    q: str = "test",
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
):
    """Runs the vector search by hand and shows what each method returns, or its exact error."""
    import importlib.metadata
    import httpx
    from app.config import settings
    from app.core.rag.embedder import embed_query
    from app.core.rag.vector_store import get_qdrant_client, count_points, _search_via_rest

    project = await db.get(Project, project_id)
    if not project or project.user_id != user.id:
        raise HTTPException(status_code=404, detail="Project not found")

    ns = project.namespace_id
    report = {"namespace": ns, "points_in_collection": await count_points(ns)}
    try:
        report["qdrant_client_version"] = importlib.metadata.version("qdrant-client")
    except Exception:
        report["qdrant_client_version"] = "unknown"

    headers = {"api-key": settings.QDRANT_API_KEY} if settings.QDRANT_API_KEY else {}
    try:
        async with httpx.AsyncClient(timeout=10) as http:
            report["qdrant_server"] = (await http.get(settings.QDRANT_URL.rstrip("/") + "/", headers=headers)).json()
    except Exception as e:
        report["qdrant_server"] = f"unreachable: {type(e).__name__}: {str(e)[:200]}"

    try:
        vector = await embed_query(q)
        report["query_vector_dim"] = len(vector)
    except Exception as e:
        report["embedding_error"] = f"{type(e).__name__}: {str(e)[:300]}"
        return report

    client = get_qdrant_client()
    try:
        vectors_cfg = (await client.get_collection(ns)).config.params.vectors
        report["collection_vector_size"] = getattr(vectors_cfg, "size", str(vectors_cfg))
    except Exception as e:
        report["collection_info_error"] = f"{type(e).__name__}: {str(e)[:300]}"

    async def via_query_points():
        return len((await client.query_points(collection_name=ns, query=vector, limit=5, with_payload=False)).points)

    async def via_search():
        return len(await client.search(collection_name=ns, query_vector=vector, limit=5, with_payload=False))

    async def via_rest():
        return len(await _search_via_rest(ns, vector, 5))

    attempts = {}
    for name, call in (("query_points", via_query_points), ("search", via_search), ("rest_search", via_rest)):
        try:
            attempts[name] = {"hits": await call()}
        except Exception as e:
            attempts[name] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
    report["attempts"] = attempts
    return report