"""Qdrant vector store client wrapper."""
import uuid
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue, FilterSelector, PayloadSchemaType
)
from app.config import settings
from app.core.rag.cache import bump_namespace_version

import logging

from app.core import observability as obs


_client: AsyncQdrantClient | None = None

logger = logging.getLogger(__name__)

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
            vectors_config=VectorParams(size=settings.EMBEDDING_DIMENSION, distance=Distance.COSINE),
        )
    # Filters on these fields (delete one document's chunks, drop stale chunks) need an index on stricter Qdrant setups.
    for field in ("document_id", "source_file"):
        try:
            await client.create_payload_index(
                collection_name=namespace_id, field_name=field, field_schema=PayloadSchemaType.KEYWORD
            )
        except Exception as e:
            logger.debug(f"Payload index on {field} not created: {e}")

async def delete_collection(namespace_id: str) -> None:
    client = get_qdrant_client()
    try:
        await client.delete_collection(namespace_id)
    except Exception:
        pass
    await bump_namespace_version(namespace_id) 

@obs.traced("qdrant_upsert")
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

async def _search_via_rest(namespace_id: str, query_vector: list[float], top_k: int) -> list:
    """Last resort: Qdrant's classic REST search endpoint (works whatever the client / server versions are)."""
    import httpx
    from types import SimpleNamespace

    headers = {"api-key": settings.QDRANT_API_KEY} if settings.QDRANT_API_KEY else {}
    async with httpx.AsyncClient(timeout=15) as http:
        response = await http.post(
            f"{settings.QDRANT_URL.rstrip('/')}/collections/{namespace_id}/points/search",
            json={"vector": query_vector, "limit": top_k, "with_payload": True},
            headers=headers,
        )
        response.raise_for_status()
        return [SimpleNamespace(id=p["id"], score=p["score"], payload=p.get("payload")) for p in response.json()["result"]]


async def search_vectors(namespace_id: str, query_vector: list[float], top_k: int = 20) -> list[dict]:
    client = get_qdrant_client()
    results, errors = None, []
    if hasattr(client, "query_points"):
        try:
            response = await client.query_points(
                collection_name=namespace_id, query=query_vector, limit=top_k, with_payload=True
            )
            results = response.points
        except Exception as e:
            errors.append(f"query_points: {type(e).__name__}: {str(e)[:200]}")
    if results is None and hasattr(client, "search"):
        try:
            results = await client.search(
                collection_name=namespace_id, query_vector=query_vector, limit=top_k, with_payload=True
            )
        except Exception as e:
            errors.append(f"search: {type(e).__name__}: {str(e)[:200]}")
    if results is None:
        try:
            results = await _search_via_rest(namespace_id, query_vector, top_k)
        except Exception as e:
            errors.append(f"rest: {type(e).__name__}: {str(e)[:200]}")
    if results is None:
        logger.error(f"Vector search failed for {namespace_id}: {' | '.join(errors)}")   # never fail silently
        obs.annotate(search_error=" | ".join(errors))
        return []
    if errors:
        logger.warning(f"Vector search needed a fallback for {namespace_id}: {' | '.join(errors)}")
        obs.annotate(search_fallback=" | ".join(errors))
    return [
        {
            "id": str(r.id),
            "text": (r.payload or {}).get("text", ""),
            "score": r.score,
            "source_file": (r.payload or {}).get("source_file", ""),
            "page": (r.payload or {}).get("page", 1),
            "lang": (r.payload or {}).get("lang", "en"),
            "payload": r.payload,
        }
        for r in results
    ]


async def sample_chunk_texts(namespace_id: str, limit: int = 600) -> list[str]:
    """A sample of the chunk texts of a project (used to find out which languages its documents are written in)."""
    client = get_qdrant_client()
    texts: list[str] = []
    offset = None
    try:
        while len(texts) < limit:
            points, offset = await client.scroll(
                collection_name=namespace_id, limit=min(256, limit - len(texts)), offset=offset,
                with_payload=["text"], with_vectors=False,
            )
            texts.extend((p.payload or {}).get("text", "") for p in points)
            if offset is None:
                break
    except Exception as e:
        logger.warning(f"Could not sample chunks of {namespace_id}: {e}")
    return texts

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
    except Exception as e:   # collection may not exist yet, but never hide a real failure: stale chunks would stay searchable
        logger.warning(f"Could not delete the chunks of document {document_id} from {namespace_id}: {e}")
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

async def count_points(namespace_id: str, document_id: str | None = None) -> int | None:
    """Number of indexed chunks in a namespace (or of one document). None if the collection can't be read."""
    client = get_qdrant_client()
    try:
        flt = None
        if document_id:
            flt = Filter(must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))])
        result = await client.count(collection_name=namespace_id, count_filter=flt, exact=True)
        return int(result.count)
    except Exception:
        return None
