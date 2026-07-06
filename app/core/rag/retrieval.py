"""Hybrid retrieval: dense (Qdrant) + sparse (BM25) merged via Reciprocal Rank Fusion."""
import asyncio
from app.core.rag.vector_store import search_vectors
from app.core.rag.bm25 import bm25_search
from app.core.rag.embedder import embed_query
from app.core.rag.language import detect_language


def reciprocal_rank_fusion(dense_results: list[dict], sparse_results: list[dict], k: int = 60) -> list[dict]:
    """Merge two ranked result lists using RRF. Returns merged list sorted by RRF score."""
    scores: dict[str, float] = {}
    chunk_map: dict[str, dict] = {}

    for rank, result in enumerate(dense_results):
        rid = result["id"]
        scores[rid] = scores.get(rid, 0) + 1 / (k + rank + 1)
        chunk_map[rid] = result

    for rank, result in enumerate(sparse_results):
        rid = result["id"]
        scores[rid] = scores.get(rid, 0) + 1 / (k + rank + 1)
        if rid not in chunk_map:
            chunk_map[rid] = result

    ranked_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)[:20]
    return [
        {**chunk_map[rid], "rrf_score": scores[rid]}
        for rid in ranked_ids
        if rid in chunk_map
    ]


async def hybrid_retrieve(
    namespace_id: str,
    query: str,
    lang: str = "en",
    top_k: int = 20,
) -> list[dict]:
    """Run dense + sparse retrieval in parallel and merge with RRF."""
    query_vector = await embed_query(query)

    dense_task = search_vectors(namespace_id, query_vector, top_k=top_k)
    sparse_task = bm25_search(namespace_id, query, lang=lang, top_n=top_k)

    dense_results, sparse_results = await asyncio.gather(dense_task, sparse_task)
    return reciprocal_rank_fusion(dense_results, sparse_results)
