"""CORS configuration and security headers middleware."""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response
from app.config import settings
from starlette.datastructures import MutableHeaders
import re


def setup_cors(app: FastAPI):
    # FRONTEND_URL is always allowed; CORS_ORIGINS / EXTRA_CORS_ORIGINS add more (duplicates removed, order kept)
    origins = list(dict.fromkeys([settings.FRONTEND_URL, *settings.CORS_ORIGINS, *settings.EXTRA_CORS_ORIGINS]))

    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-Id"],
    )


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        if settings.APP_ENV == "production":
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        return response


class RequestIdMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        import uuid
        request_id = str(uuid.uuid4())
        response = await call_next(request)
        response.headers["X-Request-Id"] = request_id
        return response


_ORIGIN_RE = re.compile(r"^(null|https?://[^\s]+)$")


class PublicApiCORSMiddleware:
    """
    /v1/* is called straight from browsers on customers' websites (any origin, including file:// and blob:),
    authenticated only by the X-API-Key header - never by cookies. Because no cookie or session gives access
    here, it is safe to echo the caller's origin (this also keeps `credentials: 'include'` fetches working).
    """

    PATH_PREFIX = "/v1/"
    ALLOW_HEADERS = "Content-Type, X-API-Key, Authorization"

    def __init__(self, app):
        self.app = app

    @staticmethod
    def _origin(scope) -> str | None:
        for key, value in scope["headers"]:
            if key == b"origin":
                origin = value.decode("latin-1")
                return origin if _ORIGIN_RE.match(origin) else None
        return None

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope["path"].startswith(self.PATH_PREFIX):
            await self.app(scope, receive, send)
            return

        origin = self._origin(scope)

        if scope["method"] == "OPTIONS":
            headers = {
                "Access-Control-Allow-Origin": origin or "*",
                "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                "Access-Control-Allow-Headers": self.ALLOW_HEADERS,
                "Access-Control-Max-Age": "86400",
                "Vary": "Origin",
            }
            if origin:
                headers["Access-Control-Allow-Credentials"] = "true"
            await Response(status_code=204, headers=headers)(scope, receive, send)
            return

        async def send_with_cors(message):
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["Access-Control-Allow-Origin"] = origin or "*"  # replaces the app-wide CORS value
                headers["Vary"] = "Origin"
                if origin:
                    headers["Access-Control-Allow-Credentials"] = "true"
                elif "access-control-allow-credentials" in headers:
                    del headers["access-control-allow-credentials"]
                headers["Access-Control-Expose-Headers"] = "X-Request-Id, Retry-After"
            await send(message)

        await self.app(scope, receive, send_with_cors)
