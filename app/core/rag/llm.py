"""GPT-4o streaming LLM client via OpenAI API."""
from openai import AsyncOpenAI
from typing import AsyncGenerator
from app.config import settings

client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)


async def stream_answer(
    user_message: str,
    context_chunks: list[dict],
    chat_history: list[dict],
    detected_lang: str = "en",
) -> AsyncGenerator[str, None]:
    """Stream GPT-4o response as SSE tokens."""
    context_text = "\n---\n".join(chunk["text"] for chunk in context_chunks)

    system_prompt = (
        f"You are a multilingual support assistant.\n"
        f"Answer in the SAME language as the user's question ({detected_lang}).\n"
        f"Use ONLY the context below. If the answer is not there, say so in {detected_lang}.\n"
        f"Do not invent information.\n\n"
        f"Context:\n{context_text}"
    )

    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(chat_history[-10:])
    messages.append({"role": "user", "content": user_message})

    stream = await client.chat.completions.create(
        model=settings.OPENAI_MODEL,
        messages=messages,
        stream=True,
    )

    async for chunk in stream:
        delta = chunk.choices[0].delta
        if delta.content:
            yield delta.content
        if chunk.choices[0].finish_reason == "stop":
            break


async def rewrite_query(query: str, chat_history: list[dict], lang: str = "en") -> str:
    """Use GPT-4o-mini to rewrite query for better retrieval. Lightweight call."""
    try:
        history_context = "\n".join(
            f"{m['role']}: {m['content']}" for m in chat_history[-4:]
        )
        prompt = (
            f"Rewrite the following question to be clearer and more specific for document retrieval.\n"
            f"Fix typos, expand abbreviations, resolve coreferences using the conversation history.\n"
            f"Preserve the original language ({lang}). Return only the rewritten question, nothing else.\n\n"
            f"Conversation history:\n{history_context}\n\n"
            f"Question: {query}"
        )

        response = await client.chat.completions.create(
            model=settings.OPENAI_REWRITE_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200,
            timeout=1.5,
        )
        rewritten = response.choices[0].message.content.strip()
        return rewritten if rewritten else query
    except Exception:
        return query  # fallback to original


async def suggest_affected_doc(changed_files: list[str], indexed_docs: list[str]) -> str:
    """Use GPT-4o-mini to suggest which doc file likely needs updating."""
    try:
        response = await client.chat.completions.create(
            model=settings.OPENAI_REWRITE_MODEL,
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
