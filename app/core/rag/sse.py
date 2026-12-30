"""Spec-compliant Server-Sent Events helpers (keeps spaces and line breaks inside tokens intact)."""
from typing import AsyncGenerator
from fastapi.responses import StreamingResponse
import logging

logger = logging.getLogger(__name__)


def sse_event(token: str) -> str:
    # A token may contain "\n"; SSE requires every line to carry its own "data:" prefix.
    return "".join(f"data: {line}\n" for line in token.split("\n")) + "\n"


async def _events(stream: AsyncGenerator[str, None]) -> AsyncGenerator[str, None]:
    try:
        async for token in stream:
            if token:
                yield sse_event(token)
    except Exception:  # never leave the visitor with a frozen or broken reply
        logger.exception("Answer stream failed")
        yield sse_event("\n\nSorry, I couldn't finish that answer. Please ask again in a moment.")
    yield "data: [DONE]\n\n"

def sse_response(stream: AsyncGenerator[str, None]) -> StreamingResponse:
    return StreamingResponse(
        _events(stream),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},  # no proxy buffering = tokens appear live
    )