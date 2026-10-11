"""Spec-compliant Server-Sent Events helpers (keeps spaces and line breaks inside tokens intact)."""
from typing import AsyncGenerator
from fastapi.responses import StreamingResponse


def sse_event(token: str) -> str:
    # A token may contain "\n"; SSE requires every line to carry its own "data:" prefix.
    return "".join(f"data: {line}\n" for line in token.split("\n")) + "\n"


async def _events(stream: AsyncGenerator[str, None]) -> AsyncGenerator[str, None]:
    async for token in stream:
        if token:
            yield sse_event(token)
    yield "data: [DONE]\n\n"


def sse_response(stream: AsyncGenerator[str, None]) -> StreamingResponse:
    return StreamingResponse(
        _events(stream),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},  # no proxy buffering = tokens appear live
    )