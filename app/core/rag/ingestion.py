"""Orchestrates the full document ingestion pipeline (traced in LangSmith: one run per stage)."""
import logging
from collections import Counter

from app.core import observability as obs
from app.core.rag.parser import parse_document
from app.core.rag.chunker import chunk_sections
from app.core.rag.language import detect_language
from app.core.rag.embedder import embed_texts
from app.core.rag.vector_store import create_collection, upsert_chunks, delete_document_points
from app.core.rag.bm25 import build_bm25_index, rebuild_bm25_from_qdrant
from app.core.redis_client import get_redis
import asyncio


logger = logging.getLogger(__name__)


async def _update_progress(document_id: str, stage: str, pct: int):
    try:
        redis = await get_redis()
        import json
        await redis.set(f"progress:{document_id}", json.dumps({"stage": stage, "pct": pct}), ex=3600)
    except Exception:
        pass


@obs.traced("ingest_document", root=True, project=obs.PROJECT_INGEST, tags=["ingest"])
async def ingest_document(
    file_bytes: bytes,
    filename: str,
    mime_type: str,
    document_id: str,
    namespace_id: str,
    project_id: str,
) -> int:
    """
    Full ingestion: parse → chunk → detect lang → embed → upsert to Qdrant → build BM25.
    Returns chunk_count.
    """
    await _update_progress(document_id, "parsing", 10)

    # 1. Parse
    with obs.span("parse", inputs={"filename": filename, "mime_type": mime_type, "bytes": len(file_bytes)}) as sp:
        sections = await asyncio.to_thread(parse_document, file_bytes, filename, mime_type)
        sp.output(sections=len(sections), chars=sum(len(s.get("text") or "") for s in sections))
        if not sections:
            sp.meta(warning="no_text_extracted")   # e.g. a scanned PDF: ingestion would 'succeed' with 0 chunks
    logger.info(f"[{document_id}] Parsed {len(sections)} sections from {filename}")
    if not sections:
        raise ValueError(
            "No readable text was found in this file. If it is a scanned PDF or an image-only document it needs OCR; "
            "otherwise it may be empty or password-protected."
        )

    await _update_progress(document_id, "chunking", 25)

    # 2. Chunk
    with obs.span("chunk", inputs={"sections": len(sections)}) as sp:
        chunks = await asyncio.to_thread(chunk_sections, sections, document_id)
        sizes = [len(c["text"]) for c in chunks]
        sp.output(
            chunks=len(chunks),
            avg_chars=round(sum(sizes) / len(sizes)) if sizes else 0,
            max_chars=max(sizes, default=0),
        )
    logger.info(f"[{document_id}] Created {len(chunks)} chunks")
    if not chunks:
        raise ValueError("This file contains text, but too little to index.")

    await _update_progress(document_id, "detecting_language", 35)

    # 3. Language detection per chunk
    with obs.span("detect_language", inputs={"chunks": len(chunks)}) as sp:
        for chunk in chunks:
            lang, conf = detect_language(chunk["text"])
            chunk["lang"] = lang
            chunk["lang_confidence"] = conf
        sp.output(
            languages=dict(Counter(c["lang"] for c in chunks)),
            low_confidence=sum(1 for c in chunks if c["lang_confidence"] < 0.5),
        )

    await _update_progress(document_id, "embedding", 50)

    # 4. Embed in batches
    texts = [chunk["text"] for chunk in chunks]
    with obs.span("embed", inputs={"texts": len(texts)}) as sp:
        embeddings = await embed_texts(texts)
        sp.output(vectors=len(embeddings), dim=len(embeddings[0]) if embeddings else 0)
        if len(embeddings) != len(texts):
            sp.meta(warning="embedding_count_mismatch")
    logger.info(f"[{document_id}] Embedded {len(embeddings)} chunks")

    await _update_progress(document_id, "indexing", 75)

    # 5. Create collection if needed and upsert
    with obs.span("upsert_vectors", inputs={"chunks": len(chunks)}) as sp:
        await create_collection(namespace_id)
        await delete_document_points(namespace_id, document_id)   # re-ingesting replaces this document's old chunks
        point_ids = await upsert_chunks(namespace_id, chunks, embeddings)
        sp.output(points=len(point_ids))

    # Attach point IDs back to chunks for BM25
    for chunk, pid in zip(chunks, point_ids):
        chunk["id"] = pid

    await _update_progress(document_id, "building_bm25", 90)

    # 6. Build/rebuild BM25 index
    with obs.span("build_bm25"):
        await rebuild_bm25_from_qdrant(namespace_id)

    await _update_progress(document_id, "done", 100)

    obs.annotate(chunk_count=len(chunks), namespace_id=namespace_id, project_id=project_id, document_id=document_id)
    logger.info(f"[{document_id}] Ingestion complete. {len(chunks)} chunks indexed.")
    return len(chunks)