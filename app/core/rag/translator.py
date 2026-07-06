"""NLLB-200 translation service — self-hosted on GPU instance."""
import httpx
import asyncio
import logging
from app.config import settings

logger = logging.getLogger(__name__)
TRANSLATION_TIMEOUT = 2.0


async def translate_to_english(text: str, source_lang: str) -> str | None:
    """Translate text to English using NLLB-200. Returns None on timeout/failure."""
    try:
        async with httpx.AsyncClient(timeout=TRANSLATION_TIMEOUT) as client:
            response = await client.post(
                f"{settings.TRANSLATION_SERVICE_URL}/translate",
                json={
                    "text": text,
                    "source_lang": source_lang,
                    "target_lang": "en",
                },
            )
            response.raise_for_status()
            return response.json()["translated_text"]
    except asyncio.TimeoutError:
        logger.warning("Translation service timed out (>2s)")
        return None
    except Exception as e:
        logger.error(f"Translation failed: {e}")
        return None
