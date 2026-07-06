# Paste this into a file called fake_embedding.py and run it
from fastapi import FastAPI
import uvicorn, random
app = FastAPI()
@app.post("/embed")
async def embed(body: dict):
    return {"embeddings": [[random.random() for _ in range(1024)] for _ in body["texts"]]}
uvicorn.run(app, port=8000)