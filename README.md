# RAG Support Service Platform

**Multilingual AI-powered customer support platform — Backend v1.1**

> Built with FastAPI · PostgreSQL · Qdrant · Redis · Telebirr · bge-m3 · GPT-4o · MCP

---

## Architecture Overview

```
Client / Agent
    │
    ▼
FastAPI (Gunicorn + Uvicorn workers)
    │
    ├── /auth          → JWT · bcrypt · Google OAuth · OTP email verify
    ├── /billing       → Telebirr H5 C2B · ETB subscriptions · webhooks
    ├── /instant       → Ephemeral 2-hour chat sessions (free tier)
    ├── /hosted        → Permanent branded chatbots (pro+)
    ├── /plugin        → Developer REST API + embeddable JS widget (pro+)
    ├── /github        → Repo ingestion, webhook/polling sync (pro+)
    ├── /mcp           → Model Context Protocol SSE endpoint
    ├── /webhooks      → Telebirr callbacks · GitHub push events
    └── /admin         → Internal management endpoints
         │
         ▼
Background Workers (Redis BullMQ)
    ├── ingest_worker    → parse → chunk → embed → upsert Qdrant + BM25
    ├── billing_worker   → renewal reminders · downgrade expired plans
    └── polling_worker   → GitHub commit polling for non-webhook repos
         │
         ▼
ML Services (self-hosted GPU)
    ├── bge-m3        :8001  → 1024-dim multilingual embeddings
    ├── mxbai-rerank  :8002  → cross-encoder reranking
    └── NLLB-200      :8003  → translation fallback (am/ti/so/om → en)
```

## RAG Pipeline

```
User Query
  → Language Detection (fastText lid.176)
  → Query Rewriting (GPT-4o-mini, <1.5s)
  → Hybrid Retrieval
      ├── Dense:  Qdrant cosine search (bge-m3, top-20)
      └── Sparse: BM25 (Redis, top-20)
  → RRF Merge (Reciprocal Rank Fusion)
  → Re-ranking (mxbai-rerank-large, top-5)
  → Translation Fallback (NLLB-200, if score < 0.35)
  → GPT-4o Streaming Response (SSE)
```

## Quick Start

### 1. Prerequisites

- Python 3.11+
- PostgreSQL 16
- Redis 7
- Qdrant (Docker)

### 2. Install

```bash
cp .env.example .env
# Fill in your API keys and credentials in .env
make install
```

### 3. Database

```bash
make upgrade          # Run Alembic migrations
```

### 4. Start ML Services (Docker)

```bash
docker compose up -d qdrant embedding reranker translation
```

### 5. Run API

```bash
make dev              # Development with hot-reload
# or
make docker-up        # Full stack via Docker Compose
```

### 6. Run Workers (separate terminals)

```bash
make worker           # Ingest worker
make billing          # Billing/renewal worker
make polling          # GitHub polling worker
```

## Environment Variables

See `.env.example` for all required configuration. Key variables:

| Variable | Description |
|---|---|
| `DATABASE_URL` | PostgreSQL async URL |
| `REDIS_URL` | Redis connection URL |
| `QDRANT_URL` | Qdrant vector DB URL |
| `OPENAI_API_KEY` | GPT-4o API key |
| `TELEBIRR_APP_ID` | Telebirr merchant app ID |
| `TELEBIRR_PUBLIC_KEY` | Telebirr RSA public key for encryption |
| `ENCRYPTION_KEY` | Fernet key for DB field encryption |
| `RESEND_API_KEY` | Resend transactional email API key |
| `GOOGLE_CLIENT_ID` | Google OAuth client ID |
| `R2_ENDPOINT_URL` | Cloudflare R2 S3-compatible endpoint |

## API Endpoints Summary

| Method | Path | Auth | Description |
|---|---|---|---|
| POST | `/auth/register` | — | Register with email + password |
| POST | `/auth/login` | — | Login, get JWT + refresh cookie |
| POST | `/auth/refresh` | Cookie | Rotate access token |
| GET | `/auth/google/login` | — | Start Google OAuth |
| POST | `/billing/create-payment` | JWT | Initiate Telebirr payment |
| POST | `/instant/upload` | — | Upload doc, get session |
| POST | `/instant/chat` | session | Stream chat response (SSE) |
| POST | `/hosted/create` | JWT (pro+) | Create hosted chatbot |
| POST | `/hosted/{id}/upload` | JWT | Upload doc to bot |
| POST | `/hosted/{id}/chat` | public | Public bot chat (SSE) |
| POST | `/plugin/projects` | JWT (pro+) | Create API project |
| POST | `/v1/chat/{projectId}` | API Key | Developer chat endpoint (SSE) |
| POST | `/github/connect` | JWT (pro+) | Connect GitHub repo |
| GET | `/mcp/sse` | — | MCP SSE endpoint |
| POST | `/mcp/call` | — | Direct MCP tool call |

## Subscription Plans (ETB)

| Plan | Price | Hosted Bots | API Projects | GitHub Repos | Tokens/month |
|---|---|---|---|---|---|
| Free | 0 | 0 | 0 | 0 | 100K |
| Pro Monthly | 1,100 ETB | 3 | 5 | 3 | 5M |
| Pro Annual | 11,000 ETB | 3 | 5 | 3 | 5M |
| Enterprise Monthly | 4,500 ETB | ∞ | ∞ | ∞ | 50M |
| Enterprise Annual | 45,000 ETB | ∞ | ∞ | ∞ | 50M |

## MCP Tools

The MCP server exposes these tools to LLM agents:

- `query_namespace` — RAG query against any namespace
- `list_documents` — List indexed documents
- `ingest_url` — Fetch and index a public URL
- `get_namespace_stats` — Vector count, status
- `delete_namespace` — Wipe all index data
- `translate_text` — NLLB-200 translation
- `detect_language` — fastText language detection
- `check_subscription` — User plan and usage

## Tech Stack

| Component | Technology |
|---|---|
| API Framework | FastAPI 0.111 |
| ORM | SQLAlchemy 2.0 (async) |
| Migrations | Alembic |
| Database | PostgreSQL 16 |
| Cache / Queue | Redis 7 |
| Vector DB | Qdrant |
| Embeddings | bge-m3 (1024-dim, multilingual) |
| Reranker | mxbai-rerank-large-v1 |
| Translation | NLLB-200-distilled-600M |
| Language Detection | fastText lid.176 |
| LLM | GPT-4o / GPT-4o-mini |
| Chunking | LangChain RecursiveCharacterTextSplitter |
| Sparse Index | BM25Okapi (rank_bm25) |
| Fusion | Reciprocal Rank Fusion |
| Auth | JWT (HS256) + bcrypt + Google OAuth |
| Payments | Telebirr H5 C2B (RSA-2048) |
| Storage | Cloudflare R2 |
| Email | Resend |
| Protocols | MCP (Model Context Protocol) |
| Monitoring | Sentry |

## Project Structure

```
rag_platform/
├── app/
│   ├── main.py                    # App factory + router wiring
│   ├── config.py                  # Settings (pydantic-settings)
│   ├── core/
│   │   ├── db/
│   │   │   ├── database.py        # Async SQLAlchemy engine
│   │   │   ├── models.py          # All ORM models
│   │   │   └── schemas.py         # Pydantic request/response schemas
│   │   ├── auth/
│   │   │   ├── jwt.py             # Token creation/validation
│   │   │   ├── password.py        # bcrypt hashing
│   │   │   ├── dependencies.py    # FastAPI auth guards
│   │   │   └── oauth.py           # Google OAuth
│   │   ├── rag/
│   │   │   ├── parser.py          # PDF/DOCX/MD/RST/TXT parser
│   │   │   ├── chunker.py         # RecursiveCharacterTextSplitter
│   │   │   ├── language.py        # fastText language detection
│   │   │   ├── embedder.py        # bge-m3 embedding client
│   │   │   ├── vector_store.py    # Qdrant wrapper
│   │   │   ├── bm25.py            # BM25 index (Redis-backed)
│   │   │   ├── retrieval.py       # Hybrid retrieval + RRF
│   │   │   ├── reranker.py        # mxbai-rerank client
│   │   │   ├── translator.py      # NLLB-200 client
│   │   │   ├── llm.py             # GPT-4o streaming client
│   │   │   ├── query.py           # Full query pipeline
│   │   │   └── ingestion.py       # Full ingestion pipeline
│   │   ├── storage/r2.py          # Cloudflare R2 client
│   │   ├── email/                 # Resend + HTML templates
│   │   ├── telebirr_client/       # Telebirr payment client
│   │   ├── redis_client.py        # Redis connection singleton
│   │   └── encryption.py         # Fernet encryption
│   ├── routers/
│   │   ├── auth.py                # Auth endpoints
│   │   ├── users.py               # User profile + usage
│   │   ├── billing.py             # Subscription + payment
│   │   ├── notifications.py       # In-app notifications
│   │   └── documents.py           # Document management
│   ├── services/
│   │   ├── instant/router.py      # Instant chat service
│   │   ├── hosted/router.py       # Hosted bot service
│   │   ├── plugin_api/router.py   # Developer API service
│   │   └── github/
│   │       ├── router.py          # GitHub service endpoints
│   │       └── connector.py       # GitHub API client
│   ├── workers/
│   │   ├── jobs.py                # BullMQ job enqueueing
│   │   ├── ingest_worker.py       # Ingest + GitHub workers
│   │   ├── billing_worker.py      # Renewal + downgrade worker
│   │   └── polling_worker.py      # GitHub polling worker
│   ├── webhooks/github.py         # GitHub + Telebirr webhook handlers
│   ├── mcp_server/
│   │   ├── server.py              # MCP tool definitions + handlers
│   │   └── sse_router.py          # FastAPI SSE mount
│   ├── middleware/
│   │   ├── cors.py                # CORS + security headers
│   │   └── rate_limit.py          # Redis sliding window rate limiter
│   └── admin/router.py            # Admin endpoints
├── alembic/                       # Database migrations
├── Dockerfile                     # API server image
├── Dockerfile.worker              # Worker image
├── docker-compose.yml             # Full stack orchestration
├── Makefile                       # Developer shortcuts
├── requirements.txt
└── .env.example
```
