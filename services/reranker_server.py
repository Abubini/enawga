from fastapi import FastAPI
from sentence_transformers import CrossEncoder
import uvicorn

app = FastAPI()
model = CrossEncoder('mixedbread-ai/mxbai-rerank-large-v1')

@app.post('/rerank')
async def rerank(body: dict):
    scores = model.predict(body['pairs']).tolist()
    return {'scores': scores}

if __name__ == '__main__':
    uvicorn.run(app, host='0.0.0.0', port=8002)