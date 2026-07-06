"""BM25 sparse index stored in Redis per namespace."""
import json
import logging
from rank_bm25 import BM25Okapi
from app.core.redis_client import get_redis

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


async def bm25_search(namespace_id: str, query: str, lang: str = "en", top_n: int = 20) -> list[dict]:
    """Load BM25 index from Redis and search."""
    redis = await get_redis()
    key = f"bm25:{namespace_id}"
    data = await redis.get(key)
    if not data:
        return []

    corpus_data = json.loads(data)
    if not corpus_data:
        return []

    tokenized_corpus = [_tokenize(item["text"], item.get("lang", "en")) for item in corpus_data]
    bm25 = BM25Okapi(tokenized_corpus)

    tokenized_query = _tokenize(query, lang)
    scores = bm25.get_scores(tokenized_query)

    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_n]
    results = []
    for idx, score in ranked:
        if score > 0:
            item = corpus_data[idx]
            results.append({
                "id": item.get("id", str(idx)),
                "text": item["text"],
                "score": float(score),
            })
    return results


async def delete_bm25_index(namespace_id: str) -> None:
    redis = await get_redis()
    await redis.delete(f"bm25:{namespace_id}")
