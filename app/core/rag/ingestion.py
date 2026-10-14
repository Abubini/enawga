"""Orchestrates the full document ingestion pipeline."""
import logging
from app.core.rag.parser import parse_document
from app.core.rag.chunker import chunk_sections
from app.core.rag.language import detect_language
from app.core.rag.embedder import embed_texts
from app.core.rag.vector_store import create_collection, upsert_chunks
from app.core.rag.bm25 import build_bm25_index
from app.core.redis_client import get_redis

from app.core.rag.bm25 import rebuild_bm25_from_qdrant

logger = logging.getLogger(__name__)


async def _update_progress(document_id: str, stage: str, pct: int):
    try:
        redis = await get_redis()
        import json
        await redis.set(f"progress:{document_id}", json.dumps({"stage": stage, "pct": pct}), ex=3600)
    except Exception:
        pass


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
    sections = parse_document(file_bytes, filename, mime_type)
    logger.info(f"[{document_id}] Parsed {len(sections)} sections from {filename}")

    await _update_progress(document_id, "chunking", 25)

    # 2. Chunk
    chunks = chunk_sections(sections, document_id)
    logger.info(f"[{document_id}] Created {len(chunks)} chunks")

    await _update_progress(document_id, "detecting_language", 35)

    # 3. Language detection per chunk
    for chunk in chunks:
        lang, conf = detect_language(chunk["text"])
        chunk["lang"] = lang
        chunk["lang_confidence"] = conf

    await _update_progress(document_id, "embedding", 50)

    # 4. Embed in batches
    texts = [chunk["text"] for chunk in chunks]
    embeddings = await embed_texts(texts)
    logger.info(f"[{document_id}] Embedded {len(embeddings)} chunks")

    await _update_progress(document_id, "indexing", 75)

    # 5. Create collection if needed and upsert
    await create_collection(namespace_id)
    point_ids = await upsert_chunks(namespace_id, chunks, embeddings)

    # Attach point IDs back to chunks for BM25
    for chunk, pid in zip(chunks, point_ids):
        chunk["id"] = pid

    await _update_progress(document_id, "building_bm25", 90)

    # 6. Build/rebuild BM25 index
    await rebuild_bm25_from_qdrant(namespace_id)

    await _update_progress(document_id, "done", 100)

    logger.info(f"[{document_id}] Ingestion complete. {len(chunks)} chunks indexed.")
    return len(chunks)
