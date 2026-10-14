"""BM25 sparse index stored in Redis per namespace."""
import json
import logging
from rank_bm25 import BM25Okapi
from app.core.redis_client import get_redis

import hashlib
from collections import OrderedDict

logger = logging.getLogger(__name__)


def _tokenize(text: str, lang: str = "en") -> list[str]:
    if lang in ("am", "ti", "so", "om"):
        # Ethiopic whitespace tokenizer
        return text.split()
    else:
        # NLTK tokenizer for Latin-script languages
        try:
            from nltk.tokenize import word_tokenize
            return word_tokenize(text.lower())
        except Exception:
            return text.lower().split()


async def build_bm25_index(namespace_id: str, chunks: list[dict]) -> None:
    """Build BM25 index from chunks and store in Redis."""
    redis = await get_redis()
    corpus = [
        {
            "id": chunk.get("id", ""),
            "text": chunk["text"],
            "lang": chunk.get("lang", "en"),
        }
        for chunk in chunks
    ]
    key = f"bm25:{namespace_id}"
    await redis.set(key, json.dumps(corpus))


_BM25_CACHE: "OrderedDict[str, tuple[str, BM25Okapi, list]]" = OrderedDict()
_BM25_CACHE_MAX = 32


async def bm25_search(namespace_id: str, query: str, lang: str = "en", top_n: int = 20) -> list[dict]:
    """Load BM25 index from Redis (built once, reused until the stored corpus changes) and search."""
    redis = await get_redis()
    data = await redis.get(f"bm25:{namespace_id}")
    if not data:
        return []

    signature = hashlib.md5(data.encode("utf-8")).hexdigest()
    cached = _BM25_CACHE.get(namespace_id)
    if cached and cached[0] == signature:
        _BM25_CACHE.move_to_end(namespace_id)
        _, bm25, corpus_data = cached
    else:
        corpus_data = json.loads(data)
        if not corpus_data:
            return []
        tokenized_corpus = [_tokenize(item["text"], item.get("lang", "en")) for item in corpus_data]
        bm25 = BM25Okapi(tokenized_corpus)
        _BM25_CACHE[namespace_id] = (signature, bm25, corpus_data)
        while len(_BM25_CACHE) > _BM25_CACHE_MAX:
            _BM25_CACHE.popitem(last=False)

    scores = bm25.get_scores(_tokenize(query, lang))
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_n]
    results = []
    for idx, score in ranked:
        if score > 0:
            item = corpus_data[idx]
            results.append({"id": item.get("id", str(idx)), "text": item["text"], "score": float(score)})
    return results


async def delete_bm25_index(namespace_id: str) -> None:
    redis = await get_redis()
    await redis.delete(f"bm25:{namespace_id}")

async def rebuild_bm25_from_qdrant(namespace_id: str) -> None:
    """Rebuild the keyword index from everything currently indexed (used after deleting a document)."""
    from app.core.rag.vector_store import scroll_all_chunks

    chunks = await scroll_all_chunks(namespace_id)
    if chunks is None:
        return  # couldn't read the collection: keep the old index rather than wiping it
    if not chunks:
        await delete_bm25_index(namespace_id)
        return
    await build_bm25_index(namespace_id, chunks)
