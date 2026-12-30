"""NLLB-200 translation service. Accepts ISO codes ('am', 'ti', 'om', 'en' ...) or NLLB codes ('amh_Ethi')."""
import os
import re
import threading

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_NAME = os.getenv("TRANSLATION_MODEL", "facebook/nllb-200-distilled-600M")

# ISO 639-1 (what the API uses) -> NLLB-200 code. The API used to send 'am'/'en' directly, which NLLB does not
# understand: it then tagged the text with an unknown language and forced an <unk> first token, so every
# translation came out as garbage.
LANG_CODES = {
    "en": "eng_Latn", "am": "amh_Ethi", "ti": "tir_Ethi", "om": "gaz_Latn", "so": "som_Latn", "sw": "swh_Latn",
    "ar": "arb_Arab", "fr": "fra_Latn", "es": "spa_Latn", "de": "deu_Latn", "it": "ita_Latn", "pt": "por_Latn",
    "ru": "rus_Cyrl", "zh": "zho_Hans", "ja": "jpn_Jpan", "ko": "kor_Hang", "hi": "hin_Deva", "tr": "tur_Latn",
    "nl": "nld_Latn", "pl": "pol_Latn", "uk": "ukr_Cyrl", "vi": "vie_Latn", "id": "ind_Latn", "ms": "zsm_Latn",
    "th": "tha_Thai", "fa": "pes_Arab", "he": "heb_Hebr", "bn": "ben_Beng", "ur": "urd_Arab", "ta": "tam_Taml",
    "te": "tel_Telu", "ha": "hau_Latn", "yo": "yor_Latn", "ig": "ibo_Latn", "zu": "zul_Latn", "xh": "xho_Latn",
    "af": "afr_Latn", "rw": "kin_Latn", "mg": "plt_Latn", "sn": "sna_Latn", "ln": "lin_Latn", "lg": "lug_Latn",
    "ro": "ron_Latn", "cs": "ces_Latn", "sv": "swe_Latn", "da": "dan_Latn", "no": "nob_Latn", "fi": "fin_Latn",
    "el": "ell_Grek", "hu": "hun_Latn", "bg": "bul_Cyrl", "sr": "srp_Cyrl", "hr": "hrv_Latn", "sk": "slk_Latn",
    "ca": "cat_Latn", "tl": "tgl_Latn",
}

# Ethiopic full stop (።) and question mark (፧) end sentences just like . and ? do
_SENTENCE_END = re.compile(r"(?<=[.!?።፧፨])\s+|\n+")
_MAX_PIECE_CHARS = 400

tokenizer = None
model = None
_lock = threading.Lock()   # the tokenizer keeps the source language as state: one translation at a time


def to_nllb(code: str | None) -> str | None:
    if not code:
        return None
    return code if "_" in code else LANG_CODES.get(code.lower())


def split_text(text: str, limit: int = _MAX_PIECE_CHARS) -> list[str]:
    """Break long text into sentence-sized pieces (the model handles at most a few hundred tokens at once)."""
    pieces, current = [], ""
    for sentence in (s.strip() for s in _SENTENCE_END.split(text) if s and s.strip()):
        if current and len(current) + 1 + len(sentence) > limit:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces or [text]


def translate_sync(text: str, src: str, tgt: str) -> str:
    out = []
    with _lock:
        tokenizer.src_lang = src
        pieces = split_text(text)
        for i in range(0, len(pieces), 8):
            batch = pieces[i:i + 8]
            inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=256)
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    forced_bos_token_id=tokenizer.convert_tokens_to_ids(tgt),
                    max_new_tokens=min(256, int(inputs["input_ids"].shape[1] * 1.6) + 16),
                    num_beams=int(os.getenv("TRANSLATION_BEAMS", "1")),
                )
            out.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))
    return " ".join(out)


app = FastAPI()


@app.on_event("startup")
def load_model():
    global tokenizer, model
    print(f"Loading {MODEL_NAME} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    model.eval()
    print("Translation model ready.")


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "languages": len(LANG_CODES)}


@app.post("/translate")
async def translate(body: dict):
    text = (body.get("text") or "").strip()
    src = to_nllb(body.get("source_lang"))
    tgt = to_nllb(body.get("target_lang", "en"))
    if not text:
        raise HTTPException(status_code=400, detail="text is required")
    if not src or not tgt:
        raise HTTPException(status_code=400, detail=f"unsupported language pair: {body.get('source_lang')} -> {body.get('target_lang')}")
    if src == tgt:
        return {"translated_text": text, "source_lang": src, "target_lang": tgt}
    # Inference is CPU/GPU-bound: run it off the event loop so /health and other requests stay responsive
    translated = await run_in_threadpool(translate_sync, text, src, tgt)
    return {"translated_text": translated, "source_lang": src, "target_lang": tgt}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8003)