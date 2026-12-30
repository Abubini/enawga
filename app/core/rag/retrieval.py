"""Hybrid retrieval (vector + keyword, merged with Reciprocal Rank Fusion) that works ACROSS languages."""
import asyncio
import json
import logging
from collections import Counter

from app.core.rag.bm25 import bm25_search
from app.core.rag.cache import get_namespace_version
from app.core.rag.embedder import embed_query, embed_texts
from app.core.rag.language import detect_language
from app.core.rag.translator import translate_text
from app.core.rag.vector_store import sample_chunk_texts, search_vectors
from app.core.redis_client import get_redis

from app.core import observability as obs

from app.config import settings

logger = logging.getLogger(__name__)

LANG_SHARE_MIN = settings.RAG_LANG_SHARE_MIN        # a language counts as "a language of the documents" at 15% of the chunks
MAX_TRANSLATIONS = settings.RAG_MAX_TRANSLATIONS          # never translate a question into more than 2 languages (cost / latency)
PROFILE_TTL_SECONDS = settings.NAMESPACE_PROFILE_TTL_SECONDS


def fuse_rankings(rankings: list[list[dict]], k: int = settings.RAG_RRF_K, top: int = settings.RAG_RETRIEVAL_TOP_K) -> list[dict]:
    """Merge any number of ranked lists with Reciprocal Rank Fusion. Returns the best `top`, with an rrf_score."""
    scores: dict[str, float] = {}
    chunk_map: dict[str, dict] = {}
    for ranking in rankings:
        for rank, result in enumerate(ranking):
            rid = result["id"]
            scores[rid] = scores.get(rid, 0) + 1 / (k + rank + 1)
            chunk_map.setdefault(rid, result)
    ranked_ids = sorted(scores, key=lambda x: scores[x], reverse=True)
    fused, seen_texts = [], set()
    for rid in ranked_ids:
        text = " ".join((chunk_map[rid].get("text") or "").split())
        if text and text in seen_texts:   # the same passage indexed twice (a document that was ingested more than once)
            continue
        seen_texts.add(text)
        fused.append({**chunk_map[rid], "rrf_score": scores[rid]})
        if len(fused) >= top:
            break
    return fused


def reciprocal_rank_fusion(dense_results, sparse_results, k: int = settings.RAG_RRF_K) -> list[dict]:
    return fuse_rankings([dense_results, sparse_results], k=k, top=settings.RAG_RETRIEVAL_TOP_K)


@obs.traced("hybrid_retrieve")
async def hybrid_retrieve(namespace_id, query, lang="en", top_k: int = settings.RAG_RETRIEVAL_TOP_K, query_vector=None):
    """Vector search + keyword search for ONE phrasing of the question."""
    query_vector = query_vector or await embed_query(query)
    dense, sparse = await asyncio.gather(
        search_vectors(namespace_id, query_vector, top_k=top_k),
        bm25_search(namespace_id, query, lang=lang, top_n=top_k),
    )
    obs.annotate(dense_hits=len(dense), keyword_hits=len(sparse))   # 0 dense hits = the vector search is failing
    return fuse_rankings([dense, sparse])


@obs.traced("namespace_languages")
async def get_namespace_languages(namespace_id: str) -> list[str]:
    """
    The languages a project's documents are written in (each >= 15% of the chunks), most common first.
    Worked out from the text itself, so it is right even for documents indexed before language detection was fixed.
    Refreshed automatically whenever the documents change.
    """
    version = await get_namespace_version(namespace_id)
    key = f"nslangs:{namespace_id}:{version}"
    try:
        redis = await get_redis()
        cached = await redis.get(key)
        if cached is not None:
            return json.loads(cached)
    except Exception:
        redis = None

    texts = await sample_chunk_texts(namespace_id)
    counts = Counter(detect_language(t[:400])[0] for t in texts if t and t.strip())
    total = sum(counts.values())
    languages = [lang for lang, n in counts.most_common() if total and n / total >= LANG_SHARE_MIN]
    if redis is not None and total:
        try:
            await redis.set(key, json.dumps(languages), ex=PROFILE_TTL_SECONDS)
        except Exception:
            pass
    return languages


@obs.traced("cross_lingual_retrieve")
async def cross_lingual_retrieve(
    namespace_id: str, query: str, query_lang: str, top_k: int = settings.RAG_RETRIEVAL_TOP_K, source_langs: list[str] | None = None,
) -> tuple[list[dict], dict[str, str]]:
    """
    Find the best passages even when the question and the documents are in different languages.

    The question is searched as written AND translated into the documents' languages and into English (the language
    the models know best). If the question's language is uncertain (Amharic vs Tigrinya), it is translated from each
    candidate. Translations are only extra chances: the original question is always searched too, and the
    embedding model (bge-m3) matches across languages by itself.

    Returns (candidates, variants). variants maps a key ('am', 'en', 'en#am' ...) -> the question in that language.
    """
    doc_languages = await get_namespace_languages(namespace_id)
    targets = [lang for lang in doc_languages if lang != query_lang]
    if query_lang != "en" and "en" not in targets:
        targets.append("en")
    targets = targets[:MAX_TRANSLATIONS]

    sources = [s for s in (source_langs or [query_lang]) if s][:2] or [query_lang]
    jobs = [(target, source) for target in targets for source in sources if source != target]

    variants: dict[str, str] = {query_lang: query}
    if jobs:
        translated = await asyncio.gather(
            *(translate_text(query, source, target) for target, source in jobs), return_exceptions=True
        )
        for (target, source), text in zip(jobs, translated):
            if isinstance(text, str) and text.strip():
                key = target if target not in variants else f"{target}#{source}"
                variants[key] = text.strip()
    obs.annotate(
        query_lang=query_lang, doc_languages=doc_languages, translation_targets=targets,
        translations_requested=len(jobs), translations_received=len(variants) - 1,
    )

    vectors = await embed_texts(list(variants.values()), interactive=True)  # one call for all phrasings
    results = await asyncio.gather(
        *(hybrid_retrieve(namespace_id, text, lang=key.split("#")[0], top_k=top_k, query_vector=vector)
          for (key, text), vector in zip(variants.items(), vectors)),
        return_exceptions=True,
    )
    obs.annotate(branch_errors=[f"{type(r).__name__}: {str(r)[:200]}" for r in results if isinstance(r, Exception)])
    
    rankings = [r for r in results if not isinstance(r, Exception)]
    if not rankings:
        raise next(r for r in results if isinstance(r, Exception))
    if len(rankings) == 1:
        return rankings[0], variants
    return fuse_rankings(rankings, top=30), variants