"""Groq LLM client (free tier): warm document answers, small talk, and follow-up rewriting."""
import asyncio
import time
from groq import AsyncGroq
from typing import AsyncGenerator
from app.config import settings


from app.core import observability as obs

from app.core.rag.markers import NO_ANSWER_MARKER

from app.core.rag.langs import language_name

import logging

logger = logging.getLogger(__name__)
client = AsyncGroq(api_key=settings.GROQ_API_KEY, timeout=settings.LLM_TIMEOUT_SECONDS, max_retries=1)


def _options(model: str, max_tokens: int) -> dict:
    options = {"model": model, "max_completion_tokens": max_tokens}
    if "gpt-oss" in model:  # think briefly (faster, fewer tokens) and don't send the reasoning back
        options["extra_body"] = {"reasoning_effort": "low", "include_reasoning": False}
    return options

DEFAULT_NAME = "an AI assistant"


def _persona_name(persona: dict | None) -> str:
    return ((persona or {}).get("name") or "").strip() or DEFAULT_NAME


def _estimate_tokens(*texts: str) -> int:
    """Fallback when the API doesn't report usage: roughly 4 characters per token."""
    return max(1, sum(len(t or "") for t in texts) // 4)


def _extract_total_tokens(chunk) -> int | None:
    usage = getattr(chunk, "usage", None)
    if usage is None:
        x_groq = getattr(chunk, "x_groq", None)
        usage = getattr(x_groq, "usage", None) if x_groq is not None else None
    if usage is None:
        return None
    if isinstance(usage, dict):
        return usage.get("total_tokens")
    return getattr(usage, "total_tokens", None)


def _extract_usage(chunk) -> dict | None:
    """Token counts Groq reports at the end of a stream (prompt / completion / total)."""
    usage = getattr(chunk, "usage", None)
    if usage is None:
        x_groq = getattr(chunk, "x_groq", None)
        usage = getattr(x_groq, "usage", None) if x_groq is not None else None
    if usage is None:
        return None
    get = usage.get if isinstance(usage, dict) else (lambda k: getattr(usage, k, None))
    return {
        "input_tokens": get("prompt_tokens"),
        "output_tokens": get("completion_tokens"),
        "total_tokens": get("total_tokens"),
    }


async def _stream(
    messages: list[dict], *, model: str, usage: dict | None, temperature: float, max_tokens: int | None = None,
    trace=None, name: str = "llm_stream",
) -> AsyncGenerator[str, None]:
    """Stream tokens from Groq and add the tokens spent to usage['tokens'] when finished."""
    run = (trace or obs.NULL).child(
        name, run_type="llm",
        inputs={"messages": messages},
        metadata={"ls_provider": "groq", "ls_model_name": model, "ls_temperature": temperature, "model": model},
    )
    started = time.perf_counter()
    first_token_ms = None
    reported: dict = {}
    produced: list[str] = []
    error = None
    interrupted = False
    try:
        kwargs = {"messages": messages, "stream": True, "temperature": temperature,
                  **_options(model, max_tokens or settings.LLM_ANSWER_MAX_TOKENS)}
        stream = await client.chat.completions.create(**kwargs)
        async for chunk in stream:
            got = _extract_usage(chunk)
            if got and got.get("total_tokens"):
                reported = got
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta and delta.content:
                if first_token_ms is None:
                    first_token_ms = int((time.perf_counter() - started) * 1000)
                produced.append(delta.content)
                yield delta.content
    except (GeneratorExit, asyncio.CancelledError):
        interrupted = True   # the visitor closed the chat mid-answer
        raise
    except Exception as exc:
        error = exc
        raise
    finally:
        reported_tokens = reported.get("total_tokens")
        spent = reported_tokens or _estimate_tokens(*[m["content"] for m in messages], "".join(produced))
        if error and not produced:
            spent = 0  # never bill the bot's owner for a call that failed
        if usage is not None:
            usage["tokens"] = usage.get("tokens", 0) + spent
        run.meta(
            first_token_ms=first_token_ms, total_ms=int((time.perf_counter() - started) * 1000),
            interrupted=interrupted, tokens=spent, tokens_estimated=not reported_tokens,
        )
        run.output(choices=[{"message": {"role": "assistant", "content": "".join(produced)}}])
        if reported.get("input_tokens") and reported.get("output_tokens"):
            run.output(usage_metadata={k: v for k, v in reported.items() if v})   # LangSmith shows token counts from this
        run.finish(error=error)

# ── Answers grounded in the documents ─────────────────────────────────────────

def _answer_prompt(
    context_chunks: list[dict], lang: str, persona: dict | None, low_confidence: bool, question_hint: str | None = None,
) -> str:
    if context_chunks:
        passages = "\n---\n".join(chunk["text"] for chunk in context_chunks)
    else:
        passages = "(No relevant passages were found for this message.)"
    weak_note = (
        "\nNote: the Passages below matched this question only weakly. Use them only if they really answer it; "
        "otherwise follow rule 2.\n"
        if low_confidence else ""
    )
    hint_note = (
        f"\nFor your understanding only, a machine translation of the user's question into English (it may be "
        f"imperfect, the user's own wording is what counts): {question_hint}\n"
        if question_hint else ""
    )
    return (
        f"You are {_persona_name(persona)}, a warm, friendly and knowledgeable assistant who helps people with "
        f"questions about the documents you have been given. Talk like a kind, capable person - not like a search engine.\n\n"
        f"Language: reply in the same language AND script as the user's latest message. (Automatic detection guessed "
        f"{language_name(lang)}, but it can be wrong for related languages, so trust the message itself.)\n"
        f"The Passages may be written in a different language than the question. That is normal: read them, understand "
        f"them, and answer in the user's language. A language difference is NEVER a reason to say you have no information.\n\n"
        f"How to sound:\n"
        f"- Natural and conversational, in short paragraphs. Never say \"according to the context/passages/documents\" - just answer.\n"
        f"- Respond to the person, not only the question. If they also say hello or thanks, acknowledge it in a few words first. "
        f"If they seem confused or frustrated, be kind and reassuring.\n"
        f"- Vary how you open; don't start every reply with the same phrase and don't over-praise (\"Great question!\").\n"
        f"- Write plain text only: no markdown, no asterisks, no headings. For steps or options use simple lines starting with \"-\" or numbers.\n"
        f"- Keep it as short as possible while still complete. When it genuinely helps, end with one short, relevant "
        f"follow-up offer or question (not every time).\n\n"
        f"How to stay accurate:\n"
        f"1. Facts about the subject (prices, dates, policies, names, steps) must come ONLY from the Passages below. Never invent or guess them.\n"
        f"2. If the Passages do not answer the question, begin your reply with the exact text {NO_ANSWER_MARKER} followed by a "
        f"space (it is removed automatically and never shown to the user), then say so kindly and briefly and offer something "
        f"useful: ask what they are trying to do, suggest rephrasing, or mention a related topic you can help with. Do not "
        f"pretend. Use {NO_ANSWER_MARKER} ONLY when you truly could not answer - never when you gave an answer (even a partial "
        f"one), asked a clarifying question, or answered from the conversation itself.\n"
        f"3. If the question is ambiguous, ask ONE short clarifying question instead of guessing.\n"
        f"4. You can see the conversation so far. Use it to understand follow-ups (\"and the second one?\", \"why?\") and to "
        f"answer questions about the conversation itself (\"what did I just ask?\"). That information is allowed even though "
        f"it is not in the Passages.\n"
        f"{weak_note}{hint_note}\n"
        f"Passages:\n{passages}"
    )


async def stream_answer(
    user_message: str,
    context_chunks: list[dict],
    chat_history: list[dict],
    detected_lang: str = "en",
    usage: dict | None = None,
    persona: dict | None = None,
    low_confidence: bool = False,
    question_hint: str | None = None,
    trace=None,
) -> AsyncGenerator[str, None]:
    messages = [{
        "role": "system",
        "content": _answer_prompt(context_chunks, detected_lang, persona, low_confidence, question_hint),
    }]
    messages.extend(chat_history)
    messages.append({"role": "user", "content": user_message})
    # If the main model is rate limited or down, answer with the fast one instead of failing
    for model in (settings.GROQ_MODEL, settings.GROQ_FAST_MODEL):
        started = False
        try:
            async for token in _stream(messages, model=model, usage=usage, trace=trace, name="generate_answer",
                                       temperature=settings.LLM_ANSWER_TEMPERATURE):
                started = True
                yield token
            return
        except Exception as exc:
            if started or model == settings.GROQ_FAST_MODEL:
                raise
            logger.warning(f"{model} failed ({type(exc).__name__}); using {settings.GROQ_FAST_MODEL}")


# ── Social messages: no document search, just a warm human reply ──────────────

_KIND_HINTS = {
    "greeting": "They greeted you: greet them back warmly and invite their question.",
    "how_are_you": (
        "They asked how you are: answer briefly in a friendly, human way (you're doing well and happy to help) "
        "without inventing personal stories, then turn to how you can help."
    ),
    "thanks": "They thanked you: say you're welcome warmly and offer further help.",
    "goodbye": "They are leaving: wish them well warmly.",
    "identity": (
        "They asked who or what you are: say you are {name}, an AI assistant that answers questions from the documents "
        "you have been given. Never claim to be human and never invent a creator or company."
    ),
    "capability": (
        "They asked what you can do: explain that you can answer questions about the documents you have been given, "
        "and give one short example of how they could ask."
    ),
    "ack": "They acknowledged your last reply (ok / great / got it): respond briefly and warmly and say you're here if they have more questions.",
}


async def stream_smalltalk(
    user_message: str,
    kinds: list[str],
    chat_history: list[dict],
    usage: dict | None = None,
    persona: dict | None = None,
    trace=None,
) -> AsyncGenerator[str, None]:
    name = _persona_name(persona)
    hints = "\n".join(f"- {_KIND_HINTS[k].format(name=name)}" for k in kinds if k in _KIND_HINTS)
    system_prompt = (
        f"You are {name}, a warm, friendly assistant. The user just sent a short social message.\n"
        f"Reply naturally in 1-2 short sentences, in the same language the user wrote in. Plain text only (no markdown). "
        f"Sound like a kind person, not a script, and vary your wording - don't repeat phrases from your earlier replies.\n\n"
        f"What to do:\n{hints}\n\n"
        f"Never state facts about the documents here; if they ask a real question you'll answer it next."
    )
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(chat_history[-6:])
    messages.append({"role": "user", "content": user_message})
    async for token in _stream(
        messages, model=settings.GROQ_FAST_MODEL, usage=usage, temperature=settings.LLM_SMALLTALK_TEMPERATURE, max_tokens=settings.LLM_SMALLTALK_MAX_TOKENS,
        trace=trace, name="generate_smalltalk",
    ):
        yield token


# ── Follow-up rewriting ───────────────────────────────────────────────────────

async def rewrite_query_checked(
    query: str, chat_history: list[dict], lang: str = "en", usage: dict | None = None
) -> tuple[str, bool]:
    """Turn a follow-up into a standalone question. Returns (text, succeeded)."""
    try:
        history_context = "\n".join(f"{m['role']}: {m['content'][:300]}" for m in chat_history[-4:])
        prompt = (
            f"Rewrite the user's latest question as a standalone question that makes sense without the conversation.\n"
            f"Resolve pronouns and references (it, that, 'the second one', 'and the price?') using the history.\n"
            f"Fix typos. If it is already standalone, return it unchanged.\n"
            f"Keep the original language ({lang}). Return ONLY the question, nothing else.\n\n"
            f"Conversation history:\n{history_context}\n\n"
            f"Latest question: {query}"
        )
    except Exception:
        return query, False

    with obs.span(
        "rewrite_query", run_type="llm",
        inputs={"messages": [{"role": "user", "content": prompt}]},
        metadata={"ls_provider": "groq", "ls_model_name": settings.GROQ_FAST_MODEL},
    ) as sp:
        try:
            response = await client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                **_options(settings.GROQ_FAST_MODEL, settings.LLM_REWRITE_MAX_TOKENS),
                timeout=settings.LLM_REWRITE_TIMEOUT_SECONDS,
            )
            resp_usage = getattr(response, "usage", None)
            if usage is not None and resp_usage:
                usage["tokens"] = usage.get("tokens", 0) + (resp_usage.total_tokens or 0)
            rewritten = (response.choices[0].message.content or "").strip().strip('"')
            sp.output(choices=[{"message": {"role": "assistant", "content": rewritten}}], ok=bool(rewritten))
            if resp_usage and resp_usage.prompt_tokens and resp_usage.completion_tokens:
                sp.output(usage_metadata={
                    "input_tokens": resp_usage.prompt_tokens, "output_tokens": resp_usage.completion_tokens,
                    "total_tokens": resp_usage.total_tokens,
                })
            return (rewritten, True) if rewritten else (query, False)
        except Exception as exc:   # the pipeline carries on with the original question; the trace shows why
            sp.fail(exc)
            sp.meta(fallback="original_question")
            return query, False


async def rewrite_query(query: str, chat_history: list[dict], lang: str = "en") -> str:
    text, _ = await rewrite_query_checked(query, chat_history, lang)
    return text


async def suggest_affected_doc(changed_files: list[str], indexed_docs: list[str]) -> str:
    """Use fast Groq model to suggest which doc file likely needs updating."""
    try:
        response = await client.chat.completions.create(
            messages=[{
                "role": "user",
                "content": (
                    f"Changed source files: {changed_files}\n"
                    f"Indexed docs: {indexed_docs}\n"
                    "Which indexed doc is most likely affected? Return only the filename."
                ),
            }],
            **_options(settings.GROQ_FAST_MODEL, 600),
        )
        return response.choices[0].message.content.strip()
    except Exception:
        return indexed_docs[0] if indexed_docs else "unknown"