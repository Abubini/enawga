.PHONY: help install dev migrate upgrade downgrade worker billing polling mcp test lint docker-up docker-down

help:
	@echo "RAG Support Service Platform — Developer Commands"
	@echo ""
	@echo "  make install      Install Python dependencies"
	@echo "  make dev          Start API in development mode (hot-reload)"
	@echo "  make migrate      Generate a new Alembic migration"
	@echo "  make upgrade      Apply all pending migrations"
	@echo "  make downgrade    Roll back one migration"
	@echo "  make worker       Run ingest background worker"
	@echo "  make billing      Run billing background worker"
	@echo "  make polling      Run GitHub polling worker"
	@echo "  make mcp          Run MCP server (stdio)"
	@echo "  make test         Run test suite"
	@echo "  make lint         Run ruff linter"
	@echo "  make docker-up    Start all services via Docker Compose"
	@echo "  make docker-down  Stop all Docker services"

install:
	pip install -r requirements.txt
	python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
	@echo "Download fastText model: curl -L -o lid.176.bin https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"

dev:
	uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

migrate:
	alembic revision --autogenerate -m "$(msg)"

upgrade:
	alembic upgrade head

downgrade:
	alembic downgrade -1

worker:
	python -m app.workers.ingest_worker

billing:
	python -m app.workers.billing_worker

polling:
	python -m app.workers.polling_worker

mcp:
	python -m app.mcp_server.server

test:
	pytest tests/ -v --tb=short

lint:
	ruff check app/

docker-up:
	docker compose up -d --build

docker-down:
	docker compose down

docker-logs:
	docker compose logs -f api ingest-worker
