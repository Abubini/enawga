"""Cross-encoder reranker client (multilingual BAAI/bge-reranker-v2-m3, self-hosted)."""
import logging


from app.config import settings
from app.core.rag.language import detect_language

from app.core import observability as obs
from app.core.http import http_client

logger = logging.getLogger(__name__)

CONFIDENCE_THRESHOLD = settings.CONFIDENCE_THRESHOLD              # same-language, well-supported languages
WEAK_THRESHOLD = settings.WEAK_CONFIDENCE_THRESHOLD              # cross-language or lower-resource pairs (scores are naturally lower)
MAX_RERANK_CANDIDATES = settings.RERANK_MAX_CANDIDATES
BLEND = settings.RERANK_BLEND


# Languages the models are strong in. EVERY other language (known or not) is treated as "weak" automatically,
# so nothing has to be listed to make a new language work.
HIGH_RESOURCE = {
    "en", "es", "fr", "de", "it", "pt", "nl", "ru", "zh", "ja", "ko", "ar", "tr", "pl", "vi", "id", "hi",
    "uk", "sv", "cs", "ro", "el", "fa", "he", "th", "fi",
}


def chunk_language(chunk: dict) -> str:
    """Language of a passage, worked out from its text (the stored label can be wrong for older documents)."""
    if "_lang" not in chunk:
        chunk["_lang"] = detect_language(chunk.get("text", "")[:400])[0]
    return chunk["_lang"]


def _variant_for(variants: dict[str, str], lang: str) -> str | None:
    """The translation of the question into `lang` (keys look like 'am' or 'am#ti')."""
    for key, text in variants.items():
        if key.split("#")[0] == lang:
            return text
    return None


def confidence_threshold(query_lang: str, chunks: list[dict]) -> float:
    top_lang = chunks[0].get("_lang") if chunks else None
    weak = query_lang not in HIGH_RESOURCE or (
        top_lang is not None and (top_lang not in HIGH_RESOURCE or top_lang != query_lang)
    )
    return WEAK_THRESHOLD if weak else CONFIDENCE_THRESHOLD

@obs.traced("rerank")
async def rerank(
    query: str, chunks: list[dict], top_n: int = 5,
    query_variants: dict[str, str] | None = None, query_lang: str = "en",
) -> list[dict]:
    """
    Order passages by how well they answer the question.
    Every passage is scored against the question AS THE USER WROTE IT and against the translation into the passage's
    language (when there is one); the BETTER score counts. A bad machine translation can no longer hide a good
    passage, and a model that reads the original language directly (bge-reranker-v2-m3 does) is always used.
    """
    if not chunks:
        return []
    chunks = chunks[:MAX_RERANK_CANDIDATES]

    variants = query_variants or {query_lang: query}
    languages = [chunk_language(chunk) for chunk in chunks]

    pairs, owner = [], []
    for i, (chunk, lang) in enumerate(zip(chunks, languages)):
        texts = [query]
        local = _variant_for(variants, lang)
        if local and local != query:
            texts.append(local)
        for text in texts:
            pairs.append([text, chunk["text"]])
            owner.append(i)

    max_rrf = max((c.get("rrf_score", 0.0) for c in chunks), default=0.0) or 1.0
    obs.annotate(candidates=len(chunks), pairs_scored=len(pairs))

    try:
        response = await http_client().post(
            f"{settings.RERANKER_SERVICE_URL}/rerank", json={"pairs": pairs},
            timeout=settings.RERANK_TIMEOUT_SECONDS)
        response.raise_for_status()
        raw_scores = response.json()["scores"]
    except Exception as e:
        logger.error(f"Reranker service failed: {e}. Using the vector/keyword ranking.")
        obs.annotate(reranker_fallback=True, reranker_error=f"{type(e).__name__}: {str(e)[:200]}")
        ranked = [{**c, "relevance_score": 0.3 * c.get("rrf_score", 0.0) / max_rrf} for c in chunks]
        return sorted(ranked, key=lambda x: x["relevance_score"], reverse=True)[:top_n]

    best = [0.0] * len(chunks)
    for i, score in zip(owner, raw_scores):
        best[i] = max(best[i], float(score))

    scored = []
    for chunk, lang, score in zip(chunks, languages, best):
        rrf_norm = chunk.get("rrf_score", 0.0) / max_rrf
        weak_pair = query_lang not in HIGH_RESOURCE or lang not in HIGH_RESOURCE or lang != query_lang
        weight = BLEND if weak_pair else 0.0
        scored.append({
            **chunk,
            "rerank_score": score,
            "relevance_score": (1 - weight) * score + weight * rrf_norm,
        })
    scored.sort(key=lambda x: x["relevance_score"], reverse=True)
    return scored[:top_n]


def get_top_score(reranked: list[dict]) -> float:
    if not reranked:
        return 0.0
    return reranked[0].get("relevance_score", 0.0)