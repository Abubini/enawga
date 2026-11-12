"""Language names (for prompts, dashboards and exports)."""

LANGUAGE_NAMES = {
    "en": "English", "am": "Amharic", "ti": "Tigrinya", "om": "Oromo", "so": "Somali", "sw": "Swahili", "ar": "Arabic",
    "fr": "French", "es": "Spanish", "de": "German", "it": "Italian", "pt": "Portuguese", "ru": "Russian",
    "zh": "Chinese", "hi": "Hindi", "tr": "Turkish", "ja": "Japanese", "ko": "Korean", "nl": "Dutch",
    "pl": "Polish", "uk": "Ukrainian", "vi": "Vietnamese", "id": "Indonesian", "fa": "Persian", "he": "Hebrew",
    "bn": "Bengali", "ur": "Urdu", "ha": "Hausa", "yo": "Yoruba", "ig": "Igbo", "zu": "Zulu", "af": "Afrikaans",
    "sv": "Swedish", "fi": "Finnish", "el": "Greek", "th": "Thai", "ro": "Romanian", "cs": "Czech",
}


def language_name(code: str | None) -> str:
    if not code or code == "unknown":
        return "Unknown"
    return LANGUAGE_NAMES.get(code.lower(), code.upper())