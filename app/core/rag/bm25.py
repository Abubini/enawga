"""BM25 sparse index stored in Redis per namespace."""
import json
import logging
from rank_bm25 import BM25Okapi
from app.core.redis_client import get_redis

from collections import OrderedDict

import re
import unicodedata

from app.core import observability as obs
import asyncio
from app.core.rag.cache import bump_namespace_version, get_namespace_version

logger = logging.getLogger(__name__)


_WORD_RE = re.compile(r"[\w']+", re.UNICODE)
_ETHIOPIC_RE = re.compile(r"[\u1200-\u137F\u1380-\u139F\u2D80-\u2DDF\uAB00-\uAB2F]")


def _tokenize(text: str, lang: str = "en") -> list[str]:
    """
    Words for keyword search. Decided by the text itself (its script), not by a stored language label, because the
    label can be wrong (Tigrinya was labelled Amharic, Oromo labelled Finnish).
      * lower-case, punctuation removed: "ነው።" and "ነው?" both become "ነው" (the old code kept the punctuation attached)
      * Ge'ez script (Amharic, Tigrinya): also 3-letter pieces of longer words, so "ፖሊሲዎ" still matches "ፖሊሲ"
    """
    text = unicodedata.normalize("NFKC", text or "").lower().replace("\u2019", "'").replace("\u2018", "'")
    words = [w.strip("'_") for w in _WORD_RE.findall(text)]
    words = [w for w in words if w]
    if _ETHIOPIC_RE.search(text):
        pieces = []
        for word in words:
            if len(word) >= 4:
                pieces.extend(word[i:i + 3] for i in range(len(word) - 2))
        return words + pieces
    return words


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
    await redis.set(f"bm25:{namespace_id}", json.dumps(corpus))
    await bump_namespace_version(namespace_id)  # tells every API process to reload


_BM25_CACHE: "OrderedDict[str, tuple[str, BM25Okapi, list]]" = OrderedDict()
_BM25_CACHE_MAX = 32

async def _ensure_in_sync(namespace_id: str, redis) -> None:
    """The keyword index must hold exactly the chunks that are in the vector index (checked once per version)."""
    from app.core.rag.vector_store import count_points

    try:
        flag = f"bm25ok:{namespace_id}:{await get_namespace_version(namespace_id)}"
        if await redis.get(flag):
            return
        # during a large sync the version changes constantly: check at most once a minute
        if not await redis.set(f"bm25check:{namespace_id}", "1", nx=True, ex=60):
            return
        expected = await count_points(namespace_id)
        raw = await redis.get(f"bm25:{namespace_id}")
        actual = len(json.loads(raw)) if raw else 0
        if expected is not None and expected != actual:
            logger.warning(f"Keyword index of {namespace_id} is out of sync ({actual} chunks vs {expected} indexed): rebuilding it")
            await rebuild_bm25_from_qdrant(namespace_id)
        await redis.set(flag, "1", ex=3600)
    except Exception as e:
        logger.warning(f"Could not verify the keyword index of {namespace_id}: {e}")


def _load(data: str | None) -> tuple:
    corpus = json.loads(data) if data else []
    if not corpus:
        return None, []
    return BM25Okapi([_tokenize(item["text"], item.get("lang", "en")) for item in corpus]), corpus


def _rank(bm25, corpus: list, query: str, lang: str, top_n: int) -> list[dict]:
    scores = bm25.get_scores(_tokenize(query, lang))
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_n]
    return [
        {"id": corpus[i].get("id", str(i)), "text": corpus[i]["text"], "score": float(score),
         "lang": corpus[i].get("lang", "en")}
        for i, score in ranked if score > 0
    ]


@obs.traced("bm25_search")
async def bm25_search(namespace_id: str, query: str, lang: str = "en", top_n: int = 20) -> list[dict]:
    """The index is built once per document version and kept in memory: Redis is not re-read for every question."""
    redis = await get_redis()
    await _ensure_in_sync(namespace_id, redis)
    version = await get_namespace_version(namespace_id)
    cached = _BM25_CACHE.get(namespace_id)
    if not cached or cached[0] != version:
        data = await redis.get(f"bm25:{namespace_id}")
        cached = (version, *await asyncio.to_thread(_load, data))  # CPU work off the event loop
        _BM25_CACHE[namespace_id] = cached
        while len(_BM25_CACHE) > _BM25_CACHE_MAX:
            _BM25_CACHE.popitem(last=False)
    _BM25_CACHE.move_to_end(namespace_id)
    _, bm25, corpus = cached
    if bm25 is None:
        obs.annotate(bm25_index="missing")
        return []
    return await asyncio.to_thread(_rank, bm25, corpus, query, lang, top_n)


async def delete_bm25_index(namespace_id: str) -> None:
    redis = await get_redis()
    await redis.delete(f"bm25:{namespace_id}")
    await bump_namespace_version(namespace_id)

async def rebuild_bm25_from_qdrant(namespace_id: str) -> None:
    """Rebuild the keyword index from everything currently indexed (used after deleting a document)."""
    from app.core.rag.vector_store import scroll_all_chunks

    chunks = await scroll_all_chunks(namespace_id)
    if chunks is None:
        return  # couldn't read the collection: keep the old index rather than wiping it
    if not chunks:
        logger.warning(f"Could not read the vector index of {namespace_id}; keeping the old keyword index")
        await delete_bm25_index(namespace_id)
        return
    await build_bm25_index(namespace_id, chunks)
