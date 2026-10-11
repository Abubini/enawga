"""Orchestrates the full RAG query pipeline: rewrite → retrieve → rerank → translate → generate."""
import asyncio
from typing import AsyncGenerator
from app.core.rag.llm import rewrite_query, stream_answer
from app.core.rag.language import detect_language
from app.core.rag.retrieval import hybrid_retrieve
from app.core.rag.reranker import rerank, get_top_score, CONFIDENCE_THRESHOLD
from app.core.rag.translator import translate_to_english


async def run_query_pipeline(
    namespace_id: str,
    user_message: str,
    chat_history: list[dict],
) -> tuple[AsyncGenerator[str, None], dict]:
    """
    Full query pipeline. Returns (stream_generator, metadata_dict).
    metadata contains: detected_lang, top_score, translation_used, tokens_used
    """
    # 1. Language detection
    lang, lang_conf = detect_language(user_message)

    # 2. Query rewriting (lightweight, non-blocking)
    rewritten = await rewrite_query(user_message, chat_history, lang=lang)

    # 3. Hybrid retrieval
    candidates = await hybrid_retrieve(namespace_id, rewritten, lang=lang)

    # 4. Re-ranking
    top_chunks = await rerank(rewritten, candidates, top_n=5)
    top_score = get_top_score(top_chunks)

    translation_used = False

    if not top_chunks:
        async def _no_context():
            yield "I could not find any relevant information in the uploaded documents."
        return _no_context(), {"detected_lang": lang, "top_score": 0.0, "translation_used": False, "top_chunks": []}

    # 5. Translation fallback if confidence low
    if top_score < CONFIDENCE_THRESHOLD and lang != "en":
        en_query = await translate_to_english(rewritten, lang)
        if en_query:
            en_candidates = await hybrid_retrieve(namespace_id, en_query, lang="en")
            en_chunks = await rerank(en_query, en_candidates, top_n=5)
            en_score = get_top_score(en_chunks)
            if en_score > top_score:
                top_chunks = en_chunks
                top_score = en_score
                translation_used = True

    # 6. Stream LLM response
    history = [{"role": m["role"], "content": m["content"]} for m in chat_history]
    stream = stream_answer(user_message, top_chunks, history, detected_lang=lang)

    metadata = {
        "detected_lang": lang,
        "top_score": top_score,
        "translation_used": translation_used,
        "top_chunks": top_chunks,
    }

    return stream, metadata
