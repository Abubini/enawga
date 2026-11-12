"""Multilingual reranker service. Scores how well each passage answers the question (0..1)."""
import os

import uvicorn
from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from sentence_transformers import CrossEncoder

# bge-reranker-v2-m3 understands 100+ languages. The previous model (mxbai-rerank-large-v1) is English-only: it cannot
# read Amharic / Tigrinya / Oromo and scored those passages at random, pushing the right passage out of the results.
MODEL_NAME = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")

app = FastAPI()
model = CrossEncoder(MODEL_NAME, max_length=512)


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME}


@app.post("/rerank")
async def rerank(body: dict):
    pairs = body.get("pairs") or []
    if not pairs:
        return {"scores": []}
    scores = await run_in_threadpool(lambda: model.predict(pairs, batch_size=16).tolist())   # keep the server responsive
    return {"scores": scores}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8002)