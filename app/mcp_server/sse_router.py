"""Mounts MCP server as SSE endpoint in FastAPI for remote agent access."""
from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from app.mcp_server.server import server
import json
import asyncio

router = APIRouter()


@router.get("/sse")
async def mcp_sse(request: Request):
    """SSE endpoint for MCP clients (Claude Code, Claude Desktop, etc.)."""
    async def event_generator():
        # Send server capabilities
        capabilities = server.get_capabilities(
            notification_options=None,
            experimental_capabilities={},
        )
        yield f"data: {json.dumps({'type': 'capabilities', 'data': capabilities.model_dump()})}\n\n"

        while not await request.is_disconnected():
            await asyncio.sleep(15)
            yield "data: {\"type\": \"ping\"}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.post("/call")
async def mcp_call_tool(request: Request):
    """Direct tool call endpoint for MCP over HTTP (non-SSE)."""
    body = await request.json()
    tool_name = body.get("tool")
    arguments = body.get("arguments", {})

    from app.mcp_server.server import handle_call_tool
    result = await handle_call_tool(tool_name, arguments)
    return {"content": [c.model_dump() for c in result.content]}
