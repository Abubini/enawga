"""Client for the NLLB-200 translation service (any language -> any language)."""
import asyncio
import hashlib
import logging
import time

import httpx

from app.config import settings
from app.core.redis_client import get_redis

from app.core import observability as obs

logger = logging.getLogger(__name__)

TRANSLATION_TIMEOUT = settings.TRANSLATION_TIMEOUT_SECONDS      # NLLB on CPU can need several seconds, especially for the first request
CACHE_TTL_SECONDS = settings.TRANSLATION_CACHE_TTL_SECONDS  # the same question is translated once, not on every ask
BREAKER_SECONDS = settings.TRANSLATION_BREAKER_SECONDS            # after a failure, skip translation briefly instead of making every user wait

_down_until = 0.0
_unsupported: set[tuple[str, str]] = set()


@obs.traced("translate_text")
async def translate_text(text: str, source_lang: str, target_lang: str = "en") -> str | None:
    """
    Translate `text` between two languages (ISO codes such as 'am', 'ti', 'om', 'en').
    Returns None when it is not possible (same language, unsupported pair, service down) - callers then simply
    carry on with the original text.
    """
    global _down_until
    text = (text or "").strip()
    obs.annotate(source_lang=source_lang, target_lang=target_lang)
    if not text or not source_lang or source_lang == target_lang:
        obs.annotate(skipped="empty_or_same_language")
        return None
    if (source_lang, target_lang) in _unsupported:
        obs.annotate(skipped="unsupported_pair")
        return None

    key = "tr:" + hashlib.sha256(f"{source_lang}|{target_lang}|{text}".encode()).hexdigest()
    try:
        redis = await get_redis()
        cached = await redis.get(key)
        if cached:
            obs.annotate(translation_cache="hit")
            return cached
    except Exception:
        redis = None

    if time.monotonic() < _down_until:
        obs.annotate(skipped="service_recently_down")
        return None   # the service failed a moment ago

    try:
        async with httpx.AsyncClient(timeout=TRANSLATION_TIMEOUT) as client:
            response = await client.post(
                f"{settings.TRANSLATION_SERVICE_URL}/translate",
                json={"text": text, "source_lang": source_lang, "target_lang": target_lang},
            )
        if response.status_code == 400:
            _unsupported.add((source_lang, target_lang))
            logger.warning(f"Translation {source_lang}->{target_lang} is not supported by the service")
            obs.annotate(skipped="unsupported_pair")
            return None
        response.raise_for_status()
        translated = (response.json().get("translated_text") or "").strip()
    except (httpx.TimeoutException, httpx.ConnectError, asyncio.TimeoutError) as e:
        _down_until = time.monotonic() + BREAKER_SECONDS
        logger.warning(f"Translation service unavailable ({type(e).__name__}); skipping translation for {BREAKER_SECONDS}s")
        obs.annotate(failed=type(e).__name__)
        return None
    except Exception as e:
        logger.error(f"Translation failed: {e}")
        obs.annotate(failed=f"{type(e).__name__}: {str(e)[:200]}")
        return None

    if not translated:
        obs.annotate(failed="empty_translation")
        return None
    if redis is not None:
        try:
            await redis.set(key, translated, ex=CACHE_TTL_SECONDS)
        except Exception:
            pass
    return translated


async def translate_to_english(text: str, source_lang: str) -> str | None:
    """Kept for existing callers (e.g. the MCP server)."""
    return await translate_text(text, source_lang, "en")