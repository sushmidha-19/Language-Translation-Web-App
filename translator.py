from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from transformers import MarianMTModel, MarianTokenizer

app = FastAPI()

# Allow requests from all origins (you can restrict this later)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load English to French model
model_name = "Helsinki-NLP/opus-mt-en-fr"
tokenizer = MarianTokenizer.from_pretrained(model_name)
model = MarianMTModel.from_pretrained(model_name)

@app.get("/")
def read_root():
    return {"message": "Machine Translation API"}

@app.post("/translate/")
async def translate(request: Request):
    data = await request.json()
    text = data["text"]
    tokens = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
    translation = model.generate(**tokens)
    translated = tokenizer.decode(translation[0], skip_special_tokens=True)
    return {"translated_text": translated}
