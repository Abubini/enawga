"""mxbai-rerank-large-v1 cross-encoder reranker — self-hosted on GPU instance."""
import httpx
import logging
from app.config import settings

logger = logging.getLogger(__name__)
CONFIDENCE_THRESHOLD = 0.35


async def rerank(query: str, chunks: list[dict], top_n: int = 5) -> list[dict]:
    """Re-rank chunks using mxbai-rerank. Returns top_n chunks with relevance scores."""
    if not chunks:
        return []

    pairs = [[query, chunk["text"]] for chunk in chunks]

    try:
        async with httpx.AsyncClient(timeout=15) as client:
            response = await client.post(
                f"{settings.RERANKER_SERVICE_URL}/rerank",
                json={"pairs": pairs},
            )
            response.raise_for_status()
            data = response.json()
            scores = data["scores"]  # list of float relevance scores
    except Exception as e:
        logger.error(f"Reranker service failed: {e}. Using RRF scores.")
        # Fallback: use rrf_score as relevance
        for chunk in chunks:
            chunk["relevance_score"] = chunk.get("rrf_score", 0.0)
        return sorted(chunks, key=lambda x: x["relevance_score"], reverse=True)[:top_n]

    scored_chunks = []
    for chunk, score in zip(chunks, scores):
        scored_chunks.append({**chunk, "relevance_score": float(score)})

    scored_chunks.sort(key=lambda x: x["relevance_score"], reverse=True)
    return scored_chunks[:top_n]


def get_top_score(reranked: list[dict]) -> float:
    if not reranked:
        return 0.0
    return reranked[0].get("relevance_score", 0.0)
