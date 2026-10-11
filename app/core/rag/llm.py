"""Groq LLM client (free tier) — drop-in replacement for OpenAI."""
from groq import AsyncGroq
from typing import AsyncGenerator
from app.config import settings

client = AsyncGroq(api_key=settings.GROQ_API_KEY)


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


async def stream_answer(
    user_message: str,
    context_chunks: list[dict],
    chat_history: list[dict],
    detected_lang: str = "en",
    usage: dict | None = None,
) -> AsyncGenerator[str, None]:
    """Stream Groq response tokens. Adds the tokens spent to usage['tokens'] when finished."""
    if context_chunks:
        context_text = "\n---\n".join(chunk["text"] for chunk in context_chunks)
    else:
        context_text = "(No relevant passages were found in the documents for this message.)"

    system_prompt = (
        f"You are a helpful multilingual assistant that answers questions about the user's documents.\n"
        f"Reply in the SAME language as the user's latest message ({detected_lang}).\n\n"
        f"Rules:\n"
        f"1. Facts about the documents' subject must come ONLY from the Context below. Never invent facts. "
        f"If the Context does not contain the answer, say so clearly in {detected_lang}.\n"
        f"2. You can see the conversation so far. Use it to understand follow-up questions "
        f"(\"and the second one?\", \"why?\", \"explain that simply\") and to answer questions about the "
        f"conversation itself (\"what did I just ask?\", \"summarize our chat\"). Information from the "
        f"conversation is allowed even though it is not in the Context.\n"
        f"3. Be clear and concise.\n\n"
        f"Context:\n{context_text}"
    )

    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(chat_history)
    messages.append({"role": "user", "content": user_message})

    reported_tokens = None
    produced: list[str] = []
    try:
        stream = await client.chat.completions.create(
            model=settings.GROQ_MODEL,
            messages=messages,
            stream=True,
        )
        async for chunk in stream:
            total = _extract_total_tokens(chunk)
            if total:
                reported_tokens = total
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta and delta.content:
                produced.append(delta.content)
                yield delta.content
    finally:
        if usage is not None:
            spent = reported_tokens or _estimate_tokens(
                system_prompt, user_message, "".join(m["content"] for m in chat_history), "".join(produced)
            )
            usage["tokens"] = usage.get("tokens", 0) + spent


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
        response = await client.chat.completions.create(
            model=settings.GROQ_FAST_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200,
            timeout=5,
        )
        if usage is not None and getattr(response, "usage", None):
            usage["tokens"] = usage.get("tokens", 0) + (response.usage.total_tokens or 0)
        rewritten = (response.choices[0].message.content or "").strip().strip('"')
        return (rewritten, True) if rewritten else (query, False)
    except Exception:
        return query, False


async def rewrite_query(query: str, chat_history: list[dict], lang: str = "en") -> str:
    text, _ = await rewrite_query_checked(query, chat_history, lang)
    return text


async def suggest_affected_doc(changed_files: list[str], indexed_docs: list[str]) -> str:
    """Use fast Groq model to suggest which doc file likely needs updating."""
    try:
        response = await client.chat.completions.create(
            model=settings.GROQ_FAST_MODEL,
            messages=[{
                "role": "user",
                "content": (
                    f"Changed source files: {changed_files}\n"
                    f"Indexed docs: {indexed_docs}\n"
                    "Which indexed doc is most likely affected? Return only the filename."
                ),
            }],
            max_tokens=100,
        )
        return response.choices[0].message.content.strip()
    except Exception:
        return indexed_docs[0] if indexed_docs else "unknown"