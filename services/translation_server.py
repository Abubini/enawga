from fastapi import FastAPI
from transformers import pipeline
import uvicorn

app = FastAPI()
translator = pipeline('translation', model='facebook/nllb-200-distilled-600M')

@app.post('/translate')
async def translate(body: dict):
    result = translator(body['text'], src_lang=body.get('source_lang', 'am'), tgt_lang='eng_Latn', max_length=512)
    return {'translated_text': result[0]['translation_text']}

if __name__ == '__main__':
    uvicorn.run(app, host='0.0.0.0', port=8003)