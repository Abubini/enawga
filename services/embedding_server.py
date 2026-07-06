from fastapi import FastAPI
from sentence_transformers import SentenceTransformer
import uvicorn

app = FastAPI()
model = SentenceTransformer('BAAI/bge-m3')

@app.post('/embed')
async def embed(body: dict):
    vecs = model.encode(body['texts'], normalize_embeddings=True).tolist()
    return {'embeddings': vecs}

if __name__ == '__main__':
    uvicorn.run(app, host='0.0.0.0', port=8001)