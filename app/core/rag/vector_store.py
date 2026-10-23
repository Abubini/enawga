"""Qdrant vector store client wrapper."""
import uuid
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue, FilterSelector
)
from app.config import settings
from app.core.rag.cache import bump_namespace_version

_client: AsyncQdrantClient | None = None


def get_qdrant_client() -> AsyncQdrantClient:
    global _client
    if _client is None:
        kwargs = {"url": settings.QDRANT_URL}
        if settings.QDRANT_API_KEY:
            kwargs["api_key"] = settings.QDRANT_API_KEY
        _client = AsyncQdrantClient(**kwargs)
    return _client


async def create_collection(namespace_id: str) -> None:
    client = get_qdrant_client()
    exists = await client.collection_exists(namespace_id)
    if not exists:
        await client.create_collection(
            collection_name=namespace_id,
            vectors_config=VectorParams(size=1024, distance=Distance.COSINE),
        )


async def delete_collection(namespace_id: str) -> None:
    client = get_qdrant_client()
    try:
        await client.delete_collection(namespace_id)
    except Exception:
        pass
    await bump_namespace_version(namespace_id) 


async def upsert_chunks(namespace_id: str, chunks: list[dict], embeddings: list[list[float]]) -> list[str]:
    """Upsert chunks with their embeddings. Returns list of point IDs."""
    client = get_qdrant_client()
    points = []
    point_ids = []
    for chunk, embedding in zip(chunks, embeddings):
        point_id = str(uuid.uuid4())
        point_ids.append(point_id)
        points.append(PointStruct(
            id=point_id,
            vector=embedding,
            payload={
                "text": chunk["text"],
                "lang": chunk.get("lang", "en"),
                "lang_confidence": chunk.get("lang_confidence", 0.0),
                "source_file": chunk.get("source_file", ""),
                "page": chunk.get("page", 1),
                "line_start": chunk.get("line_start", 0),
                "line_end": chunk.get("line_end", 0),
                "chunk_index": chunk.get("chunk_index", 0),
                "document_id": chunk.get("document_id", ""),
            },
        ))
    if points:
        await client.upsert(collection_name=namespace_id, points=points)
        await bump_namespace_version(namespace_id)
    return point_ids


async def search_vectors(namespace_id: str, query_vector: list[float], top_k: int = 20) -> list[dict]:
    client = get_qdrant_client()
    try:
        results = await client.search(
            collection_name=namespace_id,
            query_vector=query_vector,
            limit=top_k,
            with_payload=True,
        )
        return [
            {
                "id": str(r.id),
                "text": r.payload.get("text", ""),
                "score": r.score,
                "source_file": r.payload.get("source_file", ""),
                "page": r.payload.get("page", 1),
                "lang": r.payload.get("lang", "en"),
                "payload": r.payload,
            }
            for r in results
        ]
    except Exception:
        return []


async def delete_points(namespace_id: str, point_ids: list[str]) -> None:
    client = get_qdrant_client()
    if point_ids:
        await client.delete(collection_name=namespace_id, points_selector=point_ids)
        await bump_namespace_version(namespace_id)


async def get_collection_info(namespace_id: str) -> dict:
    client = get_qdrant_client()
    try:
        info = await client.get_collection(namespace_id)
        return {
            "vectors_count": info.vectors_count,
            "status": str(info.status),
        }
    except Exception:
        return {}


async def delete_document_points(namespace_id: str, document_id: str) -> None:
    """Remove every vector that belongs to one document (matched on the document_id stored with each chunk)."""
    client = get_qdrant_client()
    try:
        await client.delete(
            collection_name=namespace_id,
            points_selector=FilterSelector(
                filter=Filter(must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))])
            ),
        )
    except Exception:
        pass  # collection may not exist (e.g. nothing was ever indexed)
    await bump_namespace_version(namespace_id)


async def scroll_all_chunks(namespace_id: str) -> list[dict] | None:
    """Read every indexed chunk (id, text, lang) of a namespace. Returns None if the collection can't be read."""
    client = get_qdrant_client()
    items: list[dict] = []
    offset = None
    try:
        while True:
            points, offset = await client.scroll(
                collection_name=namespace_id, limit=256, offset=offset, with_payload=True, with_vectors=False
            )
            for point in points:
                payload = point.payload or {}
                items.append({"id": str(point.id), "text": payload.get("text", ""), "lang": payload.get("lang", "en")})
            if offset is None:
                break
    except Exception:
        return None
    return items

async def delete_points_by_source(namespace_id: str, source_file: str) -> None:
    """Remove every vector that came from one source file (e.g. a GitHub doc file that was deleted)."""
    client = get_qdrant_client()
    try:
        await client.delete(
            collection_name=namespace_id,
            points_selector=FilterSelector(
                filter=Filter(must=[FieldCondition(key="source_file", match=MatchValue(value=source_file))])
            ),
        )
    except Exception:
        pass
    await bump_namespace_version(namespace_id)


async def delete_stale_points(namespace_id: str, source_file: str, keep_document_id: str) -> None:
    """After re-indexing a file: remove its OLD vectors (any other document_id) so nothing stale or duplicated survives."""
    client = get_qdrant_client()
    try:
        await client.delete(
            collection_name=namespace_id,
            points_selector=FilterSelector(filter=Filter(
                must=[FieldCondition(key="source_file", match=MatchValue(value=source_file))],
                must_not=[FieldCondition(key="document_id", match=MatchValue(value=keep_document_id))],
            )),
        )
    except Exception:
        pass
    await bump_namespace_version(namespace_id)
