"""bge-m3 embedding client — calls self-hosted GPU embedding service."""
import httpx
import asyncio
import logging
from app.config import settings

from app.core import observability as obs
from app.core.http import http_client

logger = logging.getLogger(__name__)
BATCH_SIZE = settings.EMBED_BATCH_SIZE
MAX_RETRIES = settings.EMBED_MAX_RETRIES

@obs.traced("embed_texts")
async def embed_texts(texts: list[str], interactive: bool = False) -> list[list[float]]:
    """Embed texts (1024-dim). interactive=True: a person is waiting, so fail fast."""
    timeout, retries = (settings.EMBED_QUERY_TIMEOUT_SECONDS, 2) if interactive else (120, MAX_RETRIES)
    all_embeddings = []
    for i in range(0, len(texts), BATCH_SIZE):
        all_embeddings.extend(await _embed_batch_with_retry(texts[i: i + BATCH_SIZE], timeout, retries))
    return all_embeddings


async def embed_query(text: str) -> list[float]:
    """Embed a single query string."""
    return (await embed_texts([text], interactive=True))[0]


async def _embed_batch_with_retry(texts: list[str], timeout: float, retries: int) -> list[list[float]]:
    last_error = None
    for attempt in range(retries):
        try:
            response = await http_client().post(
                f"{settings.EMBEDDING_SERVICE_URL}/embed", json={"texts": texts}, timeout=timeout)
            response.raise_for_status()
            return response.json()["embeddings"]
        except Exception as e:
            last_error = e
            obs.annotate(embed_failed_attempts=attempt + 1, embed_last_error=f"{type(e).__name__}: {str(e)[:200]}")
            logger.warning(f"Embedding attempt {attempt + 1} failed: {e}")
            if attempt + 1 < retries:
                await asyncio.sleep(2 ** attempt)
    raise RuntimeError(f"Embedding service failed after {retries} attempts: {last_error}")
