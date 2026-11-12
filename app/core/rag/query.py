"""Orchestrates a chat turn: small talk | cache | rewrite → retrieve → rerank → translate → generate → record."""
import asyncio
import logging
from typing import AsyncGenerator

from fastapi import HTTPException

from app.core.rag.llm import rewrite_query_checked, stream_answer, stream_smalltalk
from app.core.rag.language import detect_language, detect_language_candidates
from app.core.rag.retrieval import hybrid_retrieve
from app.core.rag.reranker import rerank, get_top_score, confidence_threshold
from app.core.rag.translator import translate_to_english
from app.core.rag.cache import get_cached_answer, set_cached_answer, is_conversation_dependent
from app.core.rag.smalltalk import classify_smalltalk, strip_leading_social
from app.core.usage import record_chat_turn

from app.core.rag.markers import NO_ANSWER_MARKER

from app.core.rag.retrieval import cross_lingual_retrieve

logger = logging.getLogger(__name__)

MAX_MESSAGE_CHARS = 2000
HISTORY_MAX_MESSAGES = 16   # last 8 exchanges are sent to the model
HISTORY_MAX_CHARS = 1200    # per message (long answers keep their beginning)

_background_tasks: set[asyncio.Task] = set()


def _spawn(coro) -> None:
    task = asyncio.create_task(coro)
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)


def _clean_history(chat_history: list[dict]) -> list[dict]:
    cleaned = []
    for m in chat_history or []:
        content = (m.get("content") or "").strip()
        if m.get("role") in ("user", "assistant") and content:
            cleaned.append({"role": m["role"], "content": content[:HISTORY_MAX_CHARS]})
    return cleaned[-HISTORY_MAX_MESSAGES:]


async def _replay(text: str, size: int = 24) -> AsyncGenerator[str, None]:
    """Stream a cached answer quickly but still with a smooth typing feel."""
    for i in range(0, len(text), size):
        yield text[i:i + size]
        await asyncio.sleep(0.008)


async def _strip_no_answer(stream: AsyncGenerator[str, None], ctx: dict) -> AsyncGenerator[str, None]:
    """
    The model starts a reply with [[NO_ANSWER]] when the documents did not contain the answer. The user never sees
    it; it is remembered in ctx so the dashboard can list real knowledge gaps.
    """
    buffer = ""
    decided = False
    skip_space = False   # after the marker, drop whitespace until the first visible character
    async for token in stream:
        if decided:
            if skip_space:
                token = token.lstrip()
                if not token:
                    continue
                skip_space = False
            yield token
            continue
        buffer += token
        head = buffer.lstrip()
        if len(head) < len(NO_ANSWER_MARKER) and NO_ANSWER_MARKER.startswith(head):
            continue  # might still turn out to be the marker: keep waiting for more characters
        decided = True
        if head.startswith(NO_ANSWER_MARKER):
            ctx["unanswered"] = True
            rest = head[len(NO_ANSWER_MARKER):].lstrip()
            if rest:
                yield rest
            else:
                skip_space = True
        else:
            yield buffer
    if not decided and buffer:
        yield buffer


async def _finalize(ctx: dict, answer: str, completed: bool) -> None:
    tokens = 0 if ctx["cached"] else ctx["usage"].get("tokens", 0)
    stored = f"{NO_ANSWER_MARKER} {answer}" if ctx["unanswered"] else answer   # analytics reads the marker back
    await record_chat_turn(
        session_id=ctx["session_id"],
        namespace_id=ctx["namespace_id"],
        question=ctx["question"],
        answer=stored,
        detected_language=ctx["lang"],
        retrieval_score=ctx["score"],
        tokens_used=tokens,
        translation_used=ctx["translation_used"],
        user_id=ctx["user_id"],
    )
    if completed and ctx["cacheable"] and not ctx["cached"] and not ctx["unanswered"]:
        await set_cached_answer(ctx["namespace_id"], ctx["cache_text"], answer, score=ctx["score"])


async def _tracked(inner: AsyncGenerator[str, None], ctx: dict) -> AsyncGenerator[str, None]:
    """Pass tokens through untouched; when finished (or the client leaves) record usage + fill the cache."""
    parts: list[str] = []
    completed = False
    try:
        async for token in inner:
            parts.append(token)
            yield token
        completed = True
    finally:
        answer = "".join(parts)
        if answer:
            _spawn(_finalize(ctx, answer, completed))  # background: never delays the end of the stream


async def run_query_pipeline(
    namespace_id: str,
    user_message: str,
    chat_history: list[dict],
    *,
    session_id: str | None = None,
    user_id: str | None = None,
    persona: dict | None = None,
) -> tuple[AsyncGenerator[str, None], dict]:
    """
    Returns (stream_generator, metadata). Pass session_id/user_id to log analytics and bill usage.
    persona = {"name": "..."} lets the assistant introduce itself by name (e.g. a hosted bot's name).
    """
    user_message = (user_message or "").strip()
    if not user_message:
        raise HTTPException(status_code=400, detail="Message is empty.")
    if len(user_message) > MAX_MESSAGE_CHARS:
        raise HTTPException(status_code=400, detail=f"Message is too long (max {MAX_MESSAGE_CHARS} characters).")

    history = _clean_history(chat_history)

    # Language: short follow-ups like "why?" are unreliable, so reuse the language of the previous user message
        # Language: short follow-ups like "why?" are unreliable, so reuse the language of the previous user message
    lang, lang_conf = detect_language(user_message)
    source_langs = [code for code, _ in detect_language_candidates(user_message)]
    if history and lang_conf < 0.6:
        previous_user = next((m["content"] for m in reversed(history) if m["role"] == "user"), None)
        if previous_user:
            lang, _ = detect_language(previous_user)
            source_langs = [code for code, _ in detect_language_candidates(previous_user)]

    usage = {"tokens": 0}
    ctx = {
        "namespace_id": namespace_id, "session_id": session_id, "user_id": user_id,
        "question": user_message, "lang": lang, "usage": usage, "score": None,
        "translation_used": False, "cached": False, "cacheable": False, "cache_text": None,
        "unanswered": False,
    }

    # ── Small talk (hi, how are you, thanks, bye ...): a warm reply, no document search at all ──
    kinds = classify_smalltalk(user_message, history)
    if kinds:
        stream = stream_smalltalk(user_message, kinds, history, usage=usage, persona=persona)
        return _tracked(stream, ctx), {"detected_lang": lang, "intent": "smalltalk", "kinds": kinds}

    # "Hi, what's your refund policy?" -> search for the real question; the reply still greets back
    search_text = strip_leading_social(user_message)
    referential = is_conversation_dependent(user_message)

    # ── Fast path 1: first message of a conversation that was answered before (no LLM, no search) ──
    if not history and not referential:
        hit = await get_cached_answer(namespace_id, search_text)
        if hit:
            ctx.update(cached=True, score=hit.get("score"))
            return _tracked(_replay(hit["answer"]), ctx), {"detected_lang": lang, "cached": True}

    # ── Make follow-ups standalone using the conversation (skipped for the first message: saves a call) ──
    if history:
        rewritten, rewrite_ok = await rewrite_query_checked(search_text, history, lang, usage)
    else:
        rewritten, rewrite_ok = search_text, True

    cache_text = None
    if not referential:
        cache_text = search_text if not history else (rewritten if rewrite_ok else None)

    # ── Fast path 2: a follow-up whose standalone form was answered before ──
    if history and cache_text:
        hit = await get_cached_answer(namespace_id, cache_text)
        if hit:
            ctx.update(cached=True, score=hit.get("score"))
            return _tracked(_replay(hit["answer"]), ctx), {"detected_lang": lang, "cached": True}

        # ── Full pipeline ──
    candidates, variants = await cross_lingual_retrieve(namespace_id, rewritten, lang, source_langs=source_langs)
    top_chunks = await rerank(rewritten, candidates, top_n=5, query_variants=variants, query_lang=lang)
    top_score = get_top_score(top_chunks)
    translation_used = len(variants) > 1   # the question was also searched in another language

    confident = bool(top_chunks) and top_score >= confidence_threshold(lang, top_chunks)
    ctx.update(
        score=top_score,
        translation_used=translation_used,
        cache_text=cache_text,
        cacheable=bool(cache_text) and confident,
    )

    # An English version of the question helps the answering model when the user writes in a language it reads poorly
    english_hint = variants.get("en") if lang != "en" else None

    # Always answer through the model - even with nothing found it replies kindly, in the user's language
    stream = _strip_no_answer(
        stream_answer(
            user_message, top_chunks, history, detected_lang=lang, usage=usage,
            persona=persona, low_confidence=bool(top_chunks) and not confident, question_hint=english_hint,
        ),
        ctx,
    )

    # Always answer through the model - even with nothing found it replies kindly, in the user's language
    stream = _strip_no_answer(
        stream_answer(
            user_message, top_chunks, history, detected_lang=lang, usage=usage,
            persona=persona, low_confidence=bool(top_chunks) and not confident,
        ),
        ctx,
    )
    metadata = {
        "detected_lang": lang,
        "top_score": top_score,
        "translation_used": translation_used,
        "top_chunks": top_chunks,
    }
    return _tracked(stream, ctx), metadata