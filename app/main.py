"""RAG Support Service Platform — FastAPI application entry point."""
import logging
from contextlib import asynccontextmanager

import sentry_sdk
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.config import settings
from app.core.db.database import engine
from app.core.redis_client import close_redis
from app.middleware.cors import setup_cors, SecurityHeadersMiddleware, RequestIdMiddleware, PublicApiCORSMiddleware

from app.core import observability

# Routers
from app.routers.auth import router as auth_router
from app.routers.users import router as users_router
from app.routers.billing import router as billing_router
from app.routers.notifications import router as notifications_router
from app.routers.documents import router as documents_router

# Service routers
from app.services.instant.router import router as instant_router
from app.services.hosted.router import router as hosted_router
from app.services.plugin_api.router import router as plugin_router
from app.services.plugin_api.router import v1_router as plugin_v1_router
from app.services.github.router import router as github_router

# Webhook routers
from app.webhooks.github import router as webhooks_router

# Admin router
from app.admin.router import router as admin_router

# MCP SSE router
from app.mcp_server.sse_router import router as mcp_router

from app.routers.dashboard import router as dashboard_router



from app.config import settings, APP_VERSION, validate_settings

logging.basicConfig(
    level=(settings.LOG_LEVEL or ("WARNING" if settings.APP_ENV == "production" else "INFO")).upper()
)
logger = logging.getLogger(__name__)


if settings.SENTRY_DSN:
    sentry_sdk.init(
        dsn=settings.SENTRY_DSN,
        traces_sample_rate=settings.SENTRY_TRACES_SAMPLE_RATE,
        environment=settings.APP_ENV,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    validate_settings()  # fail fast on an unsafe production configuration
    logger.info("Starting RAG Platform API...")
    # Warm up connections
    from app.core.rag.language import _get_model
    _get_model()
    yield
    logger.info("Shutting down...")
    await close_redis()
    await engine.dispose()
    observability.flush()


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.APP_NAME,
        description=settings.APP_DESCRIPTION,
        version=APP_VERSION,
        docs_url="/docs" if settings.SHOW_DOCS else None,
        redoc_url="/redoc" if settings.SHOW_DOCS else None,
        lifespan=lifespan,
    )

    # Middleware
    setup_cors(app)
    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(RequestIdMiddleware)
    app.add_middleware(PublicApiCORSMiddleware)

    # ── Auth ──────────────────────────────────────────────────────────────────
    app.include_router(auth_router, prefix="/auth", tags=["Authentication"])

    # ── Users ─────────────────────────────────────────────────────────────────
    app.include_router(users_router, prefix="/users", tags=["Users"])
    
    app.include_router(dashboard_router, prefix="/dashboard", tags=["Dashboard"])

    # ── Billing ───────────────────────────────────────────────────────────────
    app.include_router(billing_router, prefix="/billing", tags=["Billing"])

    # ── Notifications ──────────────────────────────────────────────────────────
    app.include_router(notifications_router, prefix="/notifications", tags=["Notifications"])

    # ── Documents ─────────────────────────────────────────────────────────────
    app.include_router(documents_router, prefix="", tags=["Documents"])

    # ── Instant Chat Service ───────────────────────────────────────────────────
    app.include_router(instant_router, prefix="/instant", tags=["Instant Chat"])

    # ── Hosted Bot Service ────────────────────────────────────────────────────
    app.include_router(hosted_router, prefix="/hosted", tags=["Hosted Bot"])

    # ── Plug & Play API Service ───────────────────────────────────────────────
    app.include_router(plugin_router, prefix="/plugin", tags=["Plug & Play API"])
    app.include_router(plugin_v1_router, prefix="/v1", tags=["Developer API v1"])

    # ── GitHub Ingestion Service ──────────────────────────────────────────────
    app.include_router(github_router, prefix="/github", tags=["GitHub Ingestion"])

    # ── Webhooks ──────────────────────────────────────────────────────────────
    app.include_router(webhooks_router, prefix="/webhooks", tags=["Webhooks"])

    # ── MCP Server ────────────────────────────────────────────────────────────
    app.include_router(mcp_router, prefix="/mcp", tags=["MCP"])

    # ── Admin ──────────────────────────────────────────────────────────────────
    app.include_router(admin_router, prefix="/admin", tags=["Admin"])

    # ── Health ────────────────────────────────────────────────────────────────
    @app.get("/health", tags=["Health"])
    async def health():
        return {"status": "ok", "version": APP_VERSION, "env": settings.APP_ENV, "tracing": observability.ENABLED}

    @app.get("/", tags=["Health"])
    async def root():
        return {"name": settings.APP_NAME, "docs": "/docs"}

    # ── Global exception handler ──────────────────────────────────────────────
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.error(f"Unhandled exception: {exc}", exc_info=True)
        if settings.SENTRY_DSN:
            sentry_sdk.capture_exception(exc)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error"},
        )

    return app


app = create_app()
