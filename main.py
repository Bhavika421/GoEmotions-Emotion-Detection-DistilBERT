from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from transformers import AutoTokenizer
from transformers import AutoModelForSequenceClassification

import torch
import torch.nn.functional as F

print("Starting API...")
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class UserInput(BaseModel):
    text: str


# ==========================
# Load Model
# ==========================

MODEL_PATH = "../emotion_model"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

print("Model loaded successfully")


model.eval()


# ==========================
# Load Emotion Names
# ==========================

with open("../backend/emotions.txt", "r") as f:
    emotions = [line.strip() for line in f]

# ==========================
# Home Route
# ==========================

@app.get("/")
def home():
    return {
        "message": "Mental Health API Running"
    }


# ==========================
# Prediction Route
# ==========================

@app.post("/predict")
def predict(data: UserInput):

    inputs = tokenizer(
        data.text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():

        outputs = model(**inputs)

        probs = torch.sigmoid(
            outputs.logits
        )[0]

        prediction = torch.argmax(
            probs
        )

        confidence = probs[
            prediction
        ].item()

    return {
        "text": data.text,
        "emotion": emotions[prediction.item()],
        "confidence": round(confidence * 100, 2)
    }


# ==========================
# Top 3 Emotions Route
# ==========================

@app.post("/predict-top3")
def predict_top3(data: UserInput):

    inputs = tokenizer(
        data.text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():

        outputs = model(**inputs)

        probs = torch.sigmoid(
            outputs.logits
        )[0]

        top_probs, top_indices = torch.topk(
            probs,
            k=3
        )

    results = []

    for p, idx in zip(top_probs, top_indices):

        results.append({
            "emotion": emotions[idx.item()],
            "confidence": round(
                p.item() * 100,
                2
            )
        })

    return {
        "text": data.text,
        "top_emotions": results
    }
