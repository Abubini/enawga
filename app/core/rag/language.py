"""Language detection using fastText lid.176.bin model."""
import logging
from app.config import settings

_model = None
logger = logging.getLogger(__name__)


def _get_model():
    global _model
    if _model is None:
        try:
            import fasttext
            _model = fasttext.load_model(settings.FASTTEXT_MODEL_PATH)
        except Exception as e:
            logger.warning(f"fastText model not loaded: {e}. Defaulting to 'en'.")
    return _model


def detect_language(text: str) -> tuple[str, float]:
    """Returns (language_code, confidence). Falls back to 'en' if model unavailable."""
    model = _get_model()
    if model is None:
        return "en", 0.5

    try:
        clean_text = text.replace("\n", " ")[:500]  # fastText works best on shorter text
        labels, probs = model.predict(clean_text, k=1)
        lang = labels[0].replace("__label__", "")
        return lang, float(probs[0])
    except Exception as e:
        logger.error(f"Language detection failed: {e}")
        return "en", 0.0
