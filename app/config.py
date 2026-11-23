from pydantic_settings import BaseSettings
from typing import List
from functools import lru_cache


class Settings(BaseSettings):
    # App
    APP_ENV: str = "development"
    SECRET_KEY: str = "change-me-in-production-256-bit-random-key"
    FRONTEND_URL: str = "http://localhost:3000"
    SHOW_DOCS: bool = True
    EXTRA_CORS_ORIGINS: List[str] = []

    # Database
    DATABASE_URL: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/rag_platform"

    # Redis
    REDIS_URL: str = "redis://localhost:6379"

    # Qdrant
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_API_KEY: str = ""

    # Embedding service (self-hosted bge-m3)
    EMBEDDING_SERVICE_URL: str = "http://localhost:8001"

    # Reranker service (self-hosted mxbai-rerank)
    RERANKER_SERVICE_URL: str = "http://localhost:8002"

    # Translation service (self-hosted NLLB-200)
    TRANSLATION_SERVICE_URL: str = "http://localhost:8003"

    # # OpenAI
    # OPENAI_API_KEY: str = ""
    # OPENAI_MODEL: str = "gpt-4o"
    # OPENAI_REWRITE_MODEL: str = "gpt-4o-mini"

    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "llama-3.3-70b-versatile"
    GROQ_FAST_MODEL: str = "llama-3.1-8b-instant"

    # Cloudflare R2
    R2_ENDPOINT_URL: str = ""
    R2_ACCESS_KEY_ID: str = ""
    R2_SECRET_ACCESS_KEY: str = ""
    R2_BUCKET_NAME: str = "rag-platform"
    CDN_URL: str = ""
    PUBLIC_API_URL: str = ""  # public URL of this API, e.g. https://api.yourdomain.com (used in embed snippets)

    # Resend Email
    RESEND_API_KEY: str = ""
    EMAIL_FROM: str = "noreply@yourdomain.com"

    # Telebirr
    TELEBIRR_APP_ID: str = ""
    TELEBIRR_APP_KEY: str = ""
    TELEBIRR_SHORT_CODE: str = ""
    TELEBIRR_PUBLIC_KEY: str = ""
    TELEBIRR_NOTIFY_URL: str = ""
    TELEBIRR_RECEIVE_NAME: str = "RAG Support Platform"

    # Encryption key for sensitive fields (Fernet - 32 bytes base64)
    ENCRYPTION_KEY: str = ""

    # Google OAuth
    GOOGLE_CLIENT_ID: str = ""
    GOOGLE_CLIENT_SECRET: str = ""

    # GitHub
    GITHUB_WEBHOOK_SECRET: str = ""

    # Sentry
    SENTRY_DSN: str = ""

    # FastText model path
    FASTTEXT_MODEL_PATH: str = "lid.176.bin"

        # LangSmith (LLM / RAG tracing)
    LANGSMITH_TRACING: bool = False
    LANGSMITH_API_KEY: str = ""
    LANGSMITH_ENDPOINT: str = "https://api.smith.langchain.com"   # EU accounts: https://eu.api.smith.langchain.com
    LANGSMITH_PROJECT: str = "rag-platform"
    LANGSMITH_WORKSPACE_ID: str = ""       # only needed if your API key spans several workspaces
    LANGSMITH_SAMPLE_RATE: float = 1.0     # share of chat turns traced (0.0-1.0). Ingestion is always traced
    LANGSMITH_HIDE_CONTENT: bool = False   # True = send timings/metadata only, never question/answer/document text

    # Plan prices in ETB
    PLAN_PRICES: dict = {
        "pro_monthly": "1100.00",
        "pro_annual": "11000.00",
        "enterprise_monthly": "4500.00",
        "enterprise_annual": "45000.00",
    }


    TRUST_PROXY_HEADERS: bool = False  # set True in production when behind nginx/Cloudflare/a load balancer

    class Config:
        env_file = ".env"
        extra = "ignore"


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()

# Plan limits
PLAN_LIMITS = {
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

PLAN_HIERARCHY = ["free", "pro", "enterprise"]

ALLOWED_MIME_TYPES = {
    "application/pdf": ".pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "text/plain": ".txt",
    "text/markdown": ".md",
    "text/x-markdown": ".md",
    "text/x-rst": ".rst",
}

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".mdx", ".rst"}
