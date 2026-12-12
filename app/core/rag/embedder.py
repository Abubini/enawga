"""bge-m3 embedding client — calls self-hosted GPU embedding service."""
import httpx
import asyncio
import logging
from app.config import settings

from app.core import observability as obs

logger = logging.getLogger(__name__)
BATCH_SIZE = settings.EMBED_BATCH_SIZE
MAX_RETRIES = settings.EMBED_MAX_RETRIES

@obs.traced("embed_texts")
async def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a list of texts. Returns list of 1024-dim L2-normalized vectors."""
    all_embeddings = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i: i + BATCH_SIZE]
        embeddings = await _embed_batch_with_retry(batch)
        all_embeddings.extend(embeddings)
    return all_embeddings


async def embed_query(text: str) -> list[float]:
    """Embed a single query string."""
    results = await embed_texts([text])
    return results[0]


async def _embed_batch_with_retry(texts: list[str]) -> list[list[float]]:
    last_error = None
    for attempt in range(MAX_RETRIES):
        try:
            async with httpx.AsyncClient(timeout=60) as client:
                response = await client.post(
                    f"{settings.EMBEDDING_SERVICE_URL}/embed",
                    json={"texts": texts},
                )
                response.raise_for_status()
                data = response.json()
                return data["embeddings"]
        except Exception as e:
            last_error = e
            obs.annotate(embed_failed_attempts=attempt + 1, embed_last_error=f"{type(e).__name__}: {str(e)[:200]}")
            wait = 2 ** attempt  # exponential backoff: 1s, 2s, 4s
            logger.warning(f"Embedding attempt {attempt + 1} failed: {e}. Retrying in {wait}s...")
            await asyncio.sleep(wait)
    raise RuntimeError(f"Embedding service failed after {MAX_RETRIES} attempts: {last_error}")
