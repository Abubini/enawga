"""Document management router: status, delete, re-ingest."""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.core.db.database import get_db
from app.core.db.models import User, Document, Project
from app.core.db.schemas import DocumentResponse
from app.core.auth.dependencies import get_current_active_user
from app.core.rag.vector_store import delete_points
from app.core.storage.r2 import delete_files

from app.core.cleanup import delete_document_data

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

    if doc.status == "processing":
        raise HTTPException(status_code=409, detail="Document is already being processed")

    from app.core.storage.r2 import download_file
    from app.workers.jobs import enqueue_ingest

    doc.status = "pending"
    doc.error_message = None

    file_bytes = await download_file(doc.storage_path)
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
