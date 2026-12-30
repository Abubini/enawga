from fastapi import FastAPI
from sentence_transformers import SentenceTransformer
import uvicorn
import threading

lock = threading.Lock()

app = FastAPI()
model = SentenceTransformer('BAAI/bge-m3')

@app.post("/embed")
def embed(body: dict):
    with lock:
        vecs = model.encode(body.get("texts", []), normalize_embeddings=True).tolist()
    return {"embeddings": vecs}

if __name__ == '__main__':
    uvicorn.run(app, host='0.0.0.0', port=8001)