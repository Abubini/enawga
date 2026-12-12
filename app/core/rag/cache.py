"""Answer cache for repeated questions + per-namespace versioning (auto-invalidates when documents change)."""
import hashlib
import json
import logging
import re
import unicodedata

from app.core.redis_client import get_redis

from app.core import observability as obs
from app.config import settings

logger = logging.getLogger(__name__)

ANSWER_TTL_SECONDS = settings.ANSWER_CACHE_TTL_SECONDS  # safety net; the version bump below is the real invalidation

# Messages whose meaning depends on the conversation. Never cached (could leak one user's chat to another).
_CONVERSATION_REFS = re.compile(
    r"\b(previous|earlier|last|prior) (question|answer|message|response|reply)\b"
    r"|\bi (asked|said|told you|mentioned)\b|\byou (said|told me|mentioned|answered)\b"
    r"|\bwe (discussed|talked)\b|\b(our|this|the) (chat|conversation)\b"
    r"|\brepeat (that|it|your)\b|\bwhat did i\b|\bsummari[sz]e (it|that|everything)\b",
    re.IGNORECASE,
)


def is_conversation_dependent(text: str) -> bool:
    return bool(_CONVERSATION_REFS.search(text or ""))


def normalize_question(text: str) -> str:
    """Lowercase, strip punctuation/extra spaces so 'What is X?' and 'what is x' share one cache entry."""
    t = unicodedata.normalize("NFKC", text or "").lower().strip()
    t = re.sub(r"[^\w\s]", " ", t, flags=re.UNICODE)
    return re.sub(r"\s+", " ", t).strip()


async def get_namespace_version(namespace_id: str) -> str:
    try:
        redis = await get_redis()
        return (await redis.get(f"rag:ver:{namespace_id}")) or "0"
    except Exception:
        return "0"


async def bump_namespace_version(namespace_id: str) -> None:
    """Call whenever a namespace's documents change - makes every cached answer for it stale instantly."""
    try:
        redis = await get_redis()
        await redis.incr(f"rag:ver:{namespace_id}")
    except Exception as e:
        logger.warning(f"Could not bump cache version for {namespace_id}: {e}")


async def _key(namespace_id: str, question: str) -> str:
    version = await get_namespace_version(namespace_id)
    digest = hashlib.sha256(f"{namespace_id}|{version}|{normalize_question(question)}".encode()).hexdigest()
    return f"rag:ans:{digest}"

@obs.traced("cache_lookup")
async def get_cached_answer(namespace_id: str, question: str) -> dict | None:
    if not normalize_question(question):
        return None
    try:
        redis = await get_redis()
        raw = await redis.get(await _key(namespace_id, question))
        return json.loads(raw) if raw else None
    except Exception as e:
        logger.warning(f"Cache read failed: {e}")
        return None


async def set_cached_answer(namespace_id: str, question: str, answer: str, score: float | None = None) -> None:
    if not answer or not normalize_question(question):
        return
    try:
        redis = await get_redis()
        await redis.set(
            await _key(namespace_id, question),
            json.dumps({"answer": answer, "score": score}),
            ex=ANSWER_TTL_SECONDS,
        )
    except Exception as e:
        logger.warning(f"Cache write failed: {e}")