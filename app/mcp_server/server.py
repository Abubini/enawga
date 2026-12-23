"""
MCP (Model Context Protocol) Server — exposes RAG platform tools to LLM agents.

Run standalone:
    python -m app.mcp_server.server

Or mount into FastAPI via SSE transport.
"""
import json
import logging
from mcp.server import Server
from mcp.server.models import InitializationOptions
from mcp.types import (
    Tool, TextContent, CallToolRequest, CallToolResult, ListToolsResult
)

logger = logging.getLogger(__name__)

server = Server("rag-platform-mcp")

TOOLS = [
    Tool(
        name="query_namespace",
        description="Query a RAG namespace with a question. Returns an AI-generated answer grounded in the indexed documents.",
        inputSchema={
            "type": "object",
            "properties": {
                "namespace_id": {
                    "type": "string",
                    "description": "The namespace ID of the project to query (e.g., 'hosted-uuid' or 'api-uuid')"
                },
                "question": {
                    "type": "string",
                    "description": "The user's question in any language"
                },
                "session_id": {
                    "type": "string",
                    "description": "Conversation session ID for context continuity"
                },
            },
            "required": ["namespace_id", "question"],
        },
    ),
    Tool(
        name="list_documents",
        description="List all documents indexed in a namespace.",
        inputSchema={
            "type": "object",
            "properties": {
                "namespace_id": {
                    "type": "string",
                    "description": "The namespace ID to inspect"
                },
            },
            "required": ["namespace_id"],
        },
    ),
    Tool(
        name="ingest_url",
        description="Fetch content from a public URL and index it into a namespace.",
        inputSchema={
            "type": "object",
            "properties": {
                "namespace_id": {"type": "string"},
                "url": {"type": "string", "description": "Public URL to fetch and index"},
                "project_id": {"type": "string"},
            },
            "required": ["namespace_id", "url", "project_id"],
        },
    ),
    Tool(
        name="get_namespace_stats",
        description="Get statistics about a namespace: vector count, document count, languages detected.",
        inputSchema={
            "type": "object",
            "properties": {
                "namespace_id": {"type": "string"},
            },
            "required": ["namespace_id"],
        },
    ),
    Tool(
        name="delete_namespace",
        description="Delete all indexed data for a namespace.",
        inputSchema={
            "type": "object",
            "properties": {
                "namespace_id": {"type": "string"},
                "confirm": {"type": "boolean", "description": "Must be true to confirm deletion"},
            },
            "required": ["namespace_id", "confirm"],
        },
    ),
    Tool(
        name="translate_text",
        description="Translate text from any language to English using NLLB-200.",
        inputSchema={
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "source_lang": {"type": "string", "description": "ISO language code (e.g., 'am', 'ti', 'so')"},
            },
            "required": ["text"],
        },
    ),
    Tool(
        name="detect_language",
        description="Detect the language of a text snippet.",
        inputSchema={
            "type": "object",
            "properties": {
                "text": {"type": "string"},
            },
            "required": ["text"],
        },
    ),
    Tool(
        name="check_subscription",
        description="Check the current plan and usage for a user.",
        inputSchema={
            "type": "object",
            "properties": {
                "user_id": {"type": "string"},
            },
            "required": ["user_id"],
        },
    ),
]


@server.list_tools()
async def handle_list_tools() -> ListToolsResult:
    return ListToolsResult(tools=TOOLS)


@server.call_tool()
async def handle_call_tool(name: str, arguments: dict) -> CallToolResult:
    try:
        if name == "query_namespace":
            result = await _tool_query_namespace(arguments)
        elif name == "list_documents":
            result = await _tool_list_documents(arguments)
        elif name == "ingest_url":
            result = await _tool_ingest_url(arguments)
        elif name == "get_namespace_stats":
            result = await _tool_get_namespace_stats(arguments)
        elif name == "delete_namespace":
            result = await _tool_delete_namespace(arguments)
        elif name == "translate_text":
            result = await _tool_translate_text(arguments)
        elif name == "detect_language":
            result = await _tool_detect_language(arguments)
        elif name == "check_subscription":
            result = await _tool_check_subscription(arguments)
        else:
            result = {"error": f"Unknown tool: {name}"}

        return CallToolResult(
            content=[TextContent(type="text", text=json.dumps(result, ensure_ascii=False, indent=2))]
        )
    except Exception as e:
        logger.error(f"MCP tool error [{name}]: {e}", exc_info=True)
        return CallToolResult(
            content=[TextContent(type="text", text=json.dumps({"error": str(e)}))]
        )


async def _tool_query_namespace(args: dict) -> dict:
    from app.core.rag.query import run_query_pipeline
    namespace_id = args["namespace_id"]
    question = args["question"]
    session_id = args.get("session_id", "mcp-session")

    from sqlalchemy import select
    from app.core.db.database import AsyncSessionLocal
    from app.core.db.models import Project
    async with AsyncSessionLocal() as db:  # MCP questions count against the owner's quota too
        owner_id = await db.scalar(select(Project.user_id).where(Project.namespace_id == namespace_id))

    full_response = ""
    stream, metadata = await run_query_pipeline(
        namespace_id, question, [], user_id=owner_id, trace_meta={"service": "mcp", "mcp_session": session_id}
    )
    async for token in stream:
        full_response += token

    return {
        "answer": full_response,
        "detected_language": metadata.get("detected_lang"),
        "top_score": metadata.get("top_score"),
        "translation_used": metadata.get("translation_used"),
    }


async def _tool_list_documents(args: dict) -> dict:
    from app.core.db.database import AsyncSessionLocal
    from app.core.db.models import Document, Project
    from sqlalchemy import select

    namespace_id = args["namespace_id"]
    async with AsyncSessionLocal() as db:
        project = await db.scalar(select(Project).where(Project.namespace_id == namespace_id))
        if not project:
            return {"error": "Namespace not found"}
        result = await db.execute(select(Document).where(Document.project_id == project.id))
        docs = result.scalars().all()
        return {
            "namespace_id": namespace_id,
            "documents": [
                {"id": d.id, "filename": d.filename, "status": d.status, "chunk_count": d.chunk_count}
                for d in docs
            ],
        }


async def _tool_ingest_url(args: dict) -> dict:
    import httpx, uuid
    namespace_id = args["namespace_id"]
    url = args["url"]
    project_id = args["project_id"]

    async with httpx.AsyncClient(timeout=15, follow_redirects=True) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        content = resp.content
        mime = resp.headers.get("content-type", "text/plain").split(";")[0].strip()

    filename = url.split("/")[-1] or "fetched_content.html"
    doc_id = str(uuid.uuid4())

    from app.core.rag.ingestion import ingest_document
    chunk_count = await ingest_document(
        file_bytes=content,
        filename=filename,
        mime_type=mime,
        document_id=doc_id,
        namespace_id=namespace_id,
        project_id=project_id,
    )
    return {"status": "indexed", "url": url, "chunk_count": chunk_count, "document_id": doc_id}


async def _tool_get_namespace_stats(args: dict) -> dict:
    from app.core.rag.vector_store import get_collection_info
    namespace_id = args["namespace_id"]
    info = await get_collection_info(namespace_id)
    return {"namespace_id": namespace_id, **info}


async def _tool_delete_namespace(args: dict) -> dict:
    if not args.get("confirm"):
        return {"error": "Set confirm=true to delete"}
    from app.core.rag.vector_store import delete_collection
    from app.core.rag.bm25 import delete_bm25_index
    namespace_id = args["namespace_id"]
    await delete_collection(namespace_id)
    await delete_bm25_index(namespace_id)
    return {"status": "deleted", "namespace_id": namespace_id}


async def _tool_translate_text(args: dict) -> dict:
    from app.core.rag.translator import translate_to_english
    from app.core.rag.language import detect_language
    text = args["text"]
    source_lang = args.get("source_lang")
    if not source_lang:
        source_lang, _ = detect_language(text)
    translated = await translate_to_english(text, source_lang)
    return {"original": text, "translated": translated, "source_lang": source_lang, "target_lang": "en"}


async def _tool_detect_language(args: dict) -> dict:
    from app.core.rag.language import detect_language
    lang, confidence = detect_language(args["text"])
    return {"language": lang, "confidence": round(confidence, 3)}


async def _tool_check_subscription(args: dict) -> dict:
    from app.core.db.database import AsyncSessionLocal
    from app.core.db.models import User, Subscription
    from sqlalchemy import select

    user_id = args["user_id"]
    async with AsyncSessionLocal() as db:
        user = await db.get(User, user_id)
        if not user:
            return {"error": "User not found"}
        sub = await db.scalar(
            select(Subscription).where(
                Subscription.user_id == user_id,
                Subscription.status == "active",
            ).order_by(Subscription.created_at.desc())
        )
        return {
            "user_id": user_id,
            "plan": user.plan,
            "subscription": {
                "status": sub.status,
                "expires_at": sub.expires_at.isoformat() if sub and sub.expires_at else None,
                "cancel_at_period_end": sub.cancel_at_period_end if sub else None,
            } if sub else None,
        }


async def run_mcp_server():
    """Run MCP server over stdio (for Claude Desktop / Claude Code integration)."""
    from mcp.server.stdio import stdio_server
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            InitializationOptions(
                server_name="rag-platform-mcp",
                server_version="1.0.0",
                capabilities=server.get_capabilities(
                    notification_options=None,
                    experimental_capabilities={},
                ),
            ),
        )


if __name__ == "__main__":
    import asyncio
    asyncio.run(run_mcp_server())
