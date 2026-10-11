FROM python:3.11-slim

# Install curl for healthchecking
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Run the heavy pip install ONCE during image compilation, not container boot
RUN pip install --no-cache-dir fastapi "uvicorn[standard]" sentence-transformers
