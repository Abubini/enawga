"""
Application configuration.

Everything that differs between environments (URLs, keys, model names, limits, timeouts, intervals ...) lives here
and is read from environment variables or the .env file. The defaults reproduce the values that used to be
hard-coded, so an existing .env keeps working unchanged. See .env.example for the complete list.
"""
import logging
from functools import lru_cache
from typing import List

from pydantic_settings import BaseSettings

logger = logging.getLogger(__name__)

APP_VERSION = "1.1.0"  # the code's version: changes with releases, not per environment
DEFAULT_SECRET_KEY = "change-me-in-production-256-bit-random-key"


class Settings(BaseSettings):
    # ── App ────────────────────────────────────────────────────────────────────
    APP_NAME: str = "RAG Support Platform"  # shown in the API docs and in e-mails
    APP_DESCRIPTION: str = "Multilingual AI-powered customer support platform"
    APP_ENV: str = "development"  # development | staging | production
    LOG_LEVEL: str = ""  # empty = INFO (WARNING in production). Or DEBUG / INFO / WARNING / ERROR
    SECRET_KEY: str = DEFAULT_SECRET_KEY
    ADMIN_API_KEY: str = ""  # admin console key; must be set in production
    FRONTEND_URL: str = "http://localhost:3000"
    PUBLIC_API_URL: str = ""  # public URL of this API, e.g. https://api.yourdomain.com (embed snippets, webhooks)
    LOCAL_API_URL: str = "http://localhost:8000"  # used for webhooks when PUBLIC_API_URL is not set (local development)
    SHOW_DOCS: bool = True
    TRUST_PROXY_HEADERS: bool = False  # set True in production when behind nginx/Cloudflare/a load balancer
    CORS_ORIGINS: List[str] = ["http://localhost:3000", "http://localhost:5173"]  # FRONTEND_URL is always allowed too
    EXTRA_CORS_ORIGINS: List[str] = []  # extra origins on top of CORS_ORIGINS
    COMPANY_LOCATION: str = "Addis Ababa, Ethiopia"  # e-mail footer

    # ── Database ───────────────────────────────────────────────────────────────
    DATABASE_URL: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/rag_platform"
    DB_POOL_SIZE: int = 20
    DB_MAX_OVERFLOW: int = 10

    # ── Redis ──────────────────────────────────────────────────────────────────
    REDIS_URL: str = "redis://localhost:6379"

    # ── Qdrant (vector database) ───────────────────────────────────────────────
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_API_KEY: str = ""

    # ── Self-hosted ML services ────────────────────────────────────────────────
    EMBEDDING_SERVICE_URL: str = "http://localhost:8001"  # bge-m3
    EMBEDDING_DIMENSION: int = 1024  # must match the embedding model's output size
    RERANKER_SERVICE_URL: str = "http://localhost:8002"  # mxbai-rerank
    TRANSLATION_SERVICE_URL: str = "http://localhost:8003"  # NLLB-200
    FASTTEXT_MODEL_PATH: str = "lid.176.bin"

    # ── LLM (Groq) ─────────────────────────────────────────────────────────────
    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "openai/gpt-oss-120b"
    GROQ_FAST_MODEL: str = "openai/gpt-oss-20b"
    LLM_ANSWER_TEMPERATURE: float = 0.3
    LLM_SMALLTALK_TEMPERATURE: float = 0.8
    LLM_SMALLTALK_MAX_TOKENS: int = 600
    LLM_REWRITE_MAX_TOKENS: int = 600
    LLM_REWRITE_TIMEOUT_SECONDS: float = 5

    LLM_ANSWER_MAX_TOKENS: int = 1500
    LLM_TIMEOUT_SECONDS: float = 30
  

    # ── RAG pipeline tuning ────────────────────────────────────────────────────
    RAG_CHUNK_SIZE: int = 512  # tokens
    RAG_CHUNK_OVERLAP: int = 64  # tokens
    RAG_MIN_CHUNK_SIZE: int = 50  # tokens
    RAG_GEEZ_CHUNK_SIZE: int = 1000  # characters (Ge'ez script: Amharic / Tigrinya)
    RAG_GEEZ_CHUNK_OVERLAP: int = 120
    RAG_GEEZ_MIN_CHUNK: int = 150
    EMBED_BATCH_SIZE: int = 32
    EMBED_MAX_RETRIES: int = 3
    RAG_RETRIEVAL_TOP_K: int = 20  # candidates fetched per search (vector and keyword)
    RAG_RRF_K: int = 60  # reciprocal-rank-fusion constant
    RAG_LANG_SHARE_MIN: float = 0.15  # a language counts as a document language at this share of the chunks
    RAG_MAX_TRANSLATIONS: int = 2  # never translate a question into more than this many languages
    RERANK_MAX_CANDIDATES: int = 12
    RERANK_BLEND: float = 0.3
    CONFIDENCE_THRESHOLD: float = 0.35  # same-language, well-supported languages
    WEAK_CONFIDENCE_THRESHOLD: float = 0.2  # cross-language or lower-resource pairs
    MAX_MESSAGE_CHARS: int = 2000
    HISTORY_MAX_MESSAGES: int = 8
    HISTORY_MAX_CHARS: int = 1200
    ANSWER_CACHE_TTL_SECONDS: int = 6 * 3600
    NAMESPACE_PROFILE_TTL_SECONDS: int = 3600
    TRANSLATION_TIMEOUT_SECONDS: float = 15.0
    TRANSLATION_CACHE_TTL_SECONDS: int = 7 * 24 * 3600
    TRANSLATION_BREAKER_SECONDS: int = 30
    RERANK_TIMEOUT_SECONDS: float = 10
    EMBED_QUERY_TIMEOUT_SECONDS: float = 10
    INGEST_CONCURRENCY: int = 2

    # ── File storage (Cloudflare R2) ───────────────────────────────────────────
    R2_ENDPOINT_URL: str = ""
    R2_ACCESS_KEY_ID: str = ""
    R2_SECRET_ACCESS_KEY: str = ""
    R2_BUCKET_NAME: str = "rag-platform"
    R2_REGION: str = "auto"
    CDN_URL: str = ""

    # ── Uploads, sessions and queues ───────────────────────────────────────────
    MAX_FILES_PER_REQUEST: int = 10
    INSTANT_SESSION_TTL_SECONDS: int = 2 * 3600
    INGEST_PAYLOAD_TTL_SECONDS: int = 3600  # how long a queued file is kept in Redis before falling back to R2

    # ── Background workers ─────────────────────────────────────────────────────
    INGEST_POLL_INTERVAL_SECONDS: float = 1.0
    INSTANT_SWEEP_INTERVAL_SECONDS: int = 600
    GITHUB_POLL_INTERVAL_SECONDS: int = 60
    BILLING_CHECK_INTERVAL_SECONDS: int = 3600
    BILLING_REMINDER_DAYS: List[int] = [7, 3, 1]  # send a renewal reminder N days before expiry
    BILLING_GRACE_DAYS: int = 3  # keep paid features this long after a subscription expires
    BILLING_RENEWAL_WINDOW_DAYS: int = 7  # the same plan can be renewed this many days before it ends
    BILLING_PAYMENT_ENABLED: bool = False  # False = users subscribe without paying (until Telebirr is ready)

    # ── Authentication ─────────────────────────────────────────────────────────
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 15
    REFRESH_TOKEN_EXPIRE_DAYS: int = 30
    BOT_TOKEN_EXPIRE_HOURS: int = 12  # unlock token of a password-protected hosted bot
    EMAIL_VERIFY_TTL_SECONDS: int = 86400
    PASSWORD_RESET_TTL_SECONDS: int = 3600
    OAUTH_STATE_TTL_SECONDS: int = 600
    COOKIE_SAMESITE: str = "strict"  # strict | lax | none

    # ── Google OAuth ───────────────────────────────────────────────────────────
    GOOGLE_CLIENT_ID: str = ""
    GOOGLE_CLIENT_SECRET: str = ""
    GOOGLE_AUTH_URL: str = "https://accounts.google.com/o/oauth2/v2/auth"
    GOOGLE_TOKEN_URL: str = "https://oauth2.googleapis.com/token"
    GOOGLE_CONF_URL: str = "https://accounts.google.com/.well-known/openid-configuration"
    GOOGLE_USERINFO_URL: str = "https://www.googleapis.com/oauth2/v2/userinfo"

    # ── GitHub ─────────────────────────────────────────────────────────────────
    GITHUB_WEBHOOK_SECRET: str = ""
    GITHUB_API_URL: str = "https://api.github.com"  # change for GitHub Enterprise
    GITHUB_WEB_URL: str = "https://github.com"
    GITHUB_TIMEOUT_SECONDS: float = 100  # bulk calls (repository data, webhooks)
    GITHUB_ACCESS_CHECK_TIMEOUT_SECONDS: float = 15  # "can this token see the repository?"
    GITHUB_TREE_TIMEOUT_SECONDS: float = 30  # listing the files of a repository

    # ── E-mail (Resend) ────────────────────────────────────────────────────────
    RESEND_API_KEY: str = ""
    EMAIL_FROM: str = "noreply@yourdomain.com"

    # ── Payments (Telebirr) ────────────────────────────────────────────────────
    TELEBIRR_APP_ID: str = ""
    TELEBIRR_APP_KEY: str = ""
    TELEBIRR_SHORT_CODE: str = ""
    TELEBIRR_PUBLIC_KEY: str = ""
    TELEBIRR_NOTIFY_URL: str = ""
    TELEBIRR_RECEIVE_NAME: str = "RAG Support Platform"
    TELEBIRR_PAY_URL: str = "https://app.ethiotelecom.et/paying/PayWeb"
    TELEBIRR_TIMEOUT_SECONDS: float = 10

    # Plan prices in ETB. Override with JSON, e.g. PLAN_PRICES={"pro_monthly": "1200.00", ...}
    PLAN_PRICES: dict = {
        "pro_monthly": "1100.00",
        "pro_annual": "11000.00",
        "enterprise_monthly": "4500.00",
        "enterprise_annual": "45000.00",
    }

    # Per-plan limit overrides as JSON; only list what changes, `null` means unlimited. Example:
    #   PLAN_LIMITS_OVERRIDES={"pro": {"docs_per_project": 30, "monthly_tokens": 8000000}, "free": {"docs_per_project": 2}}
    PLAN_LIMITS_OVERRIDES: dict = {}

    # Rate-limit overrides as JSON; only list what changes. Names are in DEFAULT_RATE_LIMITS below. Example:
    #   RATE_LIMIT_OVERRIDES={"login": {"limit": 20, "window_seconds": 900}}
    RATE_LIMIT_OVERRIDES: dict = {}

    # ── Security ───────────────────────────────────────────────────────────────
    # Encryption key for sensitive fields (Fernet, 32 bytes base64):
    #   python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
    ENCRYPTION_KEY: str = ""

    # ── Monitoring ─────────────────────────────────────────────────────────────
    SENTRY_DSN: str = ""
    SENTRY_TRACES_SAMPLE_RATE: float = 0.1

    # LangSmith (LLM / RAG tracing)
    LANGSMITH_TRACING: bool = False
    LANGSMITH_API_KEY: str = ""
    LANGSMITH_ENDPOINT: str = "https://api.smith.langchain.com"  # EU accounts: https://eu.api.smith.langchain.com
    LANGSMITH_PROJECT: str = "rag-platform"
    LANGSMITH_WORKSPACE_ID: str = ""  # only needed if your API key spans several workspaces
    LANGSMITH_SAMPLE_RATE: float = 1.0  # share of chat turns traced (0.0-1.0). Ingestion is always traced
    LANGSMITH_HIDE_CONTENT: bool = False  # True = send timings/metadata only, never question/answer/document text

    class Config:
        env_file = ".env"
        extra = "ignore"


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()


def validate_settings() -> None:
    """Called once at start-up. Fails fast on an unsafe production setup and warns about likely mistakes."""
    if settings.APP_ENV != "production":
        return
    if settings.SECRET_KEY.startswith("change-me") or len(settings.SECRET_KEY) < 32:
        raise RuntimeError(
            "SECRET_KEY is still the placeholder (or too short). Set a long random value in the environment, e.g. "
            "python -c \"import secrets; print(secrets.token_urlsafe(48))\""
        )
    warnings = {
        "ENCRYPTION_KEY": not settings.ENCRYPTION_KEY,
        "PUBLIC_API_URL": not settings.PUBLIC_API_URL,
        "FRONTEND_URL (still localhost)": "localhost" in settings.FRONTEND_URL,
        "GROQ_API_KEY": not settings.GROQ_API_KEY,
    }
    for name, bad in warnings.items():
        if bad:
            logger.warning(f"Production setting looks unset or wrong: {name}")


# ── Plan limits ────────────────────────────────────────────────────────────────
DEFAULT_PLAN_LIMITS = {
    "free": {
        "hosted_bots": 0,
        "api_projects": 0,
        "github_repos": 0,
        "docs_per_project": 1,
        "file_size_mb": 5,
        "monthly_tokens": 100_000,
    },
    "pro": {
        "hosted_bots": 3,
        "api_projects": 5,
        "github_repos": 3,
        "docs_per_project": 20,
        "file_size_mb": 50,
        "monthly_tokens": 5_000_000,
    },
    "enterprise": {
        "hosted_bots": float("inf"),
        "api_projects": float("inf"),
        "github_repos": float("inf"),
        "docs_per_project": float("inf"),
        "file_size_mb": 500,
        "monthly_tokens": 50_000_000,
    },
}


def _build_plan_limits() -> dict:
    limits = {plan: dict(values) for plan, values in DEFAULT_PLAN_LIMITS.items()}
    for plan, overrides in (settings.PLAN_LIMITS_OVERRIDES or {}).items():
        if plan not in limits or not isinstance(overrides, dict):
            logger.warning(f"PLAN_LIMITS_OVERRIDES: unknown plan '{plan}' ignored")
            continue
        for key, value in overrides.items():
            if key not in limits[plan]:
                logger.warning(f"PLAN_LIMITS_OVERRIDES: unknown limit '{key}' for plan '{plan}' ignored")
                continue
            limits[plan][key] = float("inf") if value is None else value
    return limits


PLAN_LIMITS = _build_plan_limits()
PLAN_HIERARCHY = ["free", "pro", "enterprise"]

# ── Rate limits: name -> (allowed requests, window in seconds) ─────────────────
DEFAULT_RATE_LIMITS = {
    "register": (5, 3600),
    "resend_verify": (3, 3600),
    "login": (10, 900),
    "forgot_password": (3, 3600),
    "bot_password": (10, 600),
    "instant_upload": (50, 3600),
    "api_management": (120, 60),
    "api_upload": (20, 60),
    "faq_export": (10, 60),
}


def rate_limit(name: str) -> dict:
    """Keyword arguments for rate_limit_by_ip() / check_rate_limit(): rate_limit("login") -> {limit, window_seconds}."""
    limit, window = DEFAULT_RATE_LIMITS[name]
    override = (settings.RATE_LIMIT_OVERRIDES or {}).get(name) or {}
    return {
        "limit": int(override.get("limit", limit)),
        "window_seconds": int(override.get("window_seconds", window)),
    }


# ── File types ─────────────────────────────────────────────────────────────────
ALLOWED_MIME_TYPES = {
    "application/pdf": ".pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "text/plain": ".txt",
    "text/markdown": ".md",
    "text/x-markdown": ".md",
    "text/x-rst": ".rst",
}

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".mdx", ".rst"}