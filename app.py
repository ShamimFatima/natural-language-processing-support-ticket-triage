import os
import re
from typing import List

import joblib
import spacy
from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import pipeline

MODEL_DIR = os.environ.get("MODEL_DIR", "models")

clf = joblib.load(f"{MODEL_DIR}/ticket_clf.joblib")
nlp = spacy.load(f"{MODEL_DIR}/ner_pipeline")
sentiment = pipeline(
    "sentiment-analysis",
    model=f"{MODEL_DIR}/sentiment",
    tokenizer=f"{MODEL_DIR}/sentiment",
    device=-1,
)

ENTITY_LABELS = {"ORDER_ID", "ERROR_CODE", "EMAIL", "DEVICE", "MONEY", "DATE"}
URGENT_RE = re.compile(r"(?i)\b(urgent|asap|immediately)\b")

app = FastAPI(title="Northwind Ticket Triage API", version="1.0.0")


class Ticket(BaseModel):
    text: str = Field(..., min_length=3, max_length=5000)


class Batch(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=32)


def extract_entities(doc):
    entities = []
    seen = set()

    for ent in doc.ents:
        key = (ent.label_, ent.text)
        if ent.label_ in ENTITY_LABELS and key not in seen:
            seen.add(key)
            entities.append({
                "label": ent.label_,
                "text": ent.text,
                "start": ent.start_char,
                "end": ent.end_char,
            })

    return entities


def compute_priority(text: str, label: str, score: float) -> str:
    if URGENT_RE.search(text) or (label == "NEGATIVE" and score >= 0.98):
        return "high"
    if label == "NEGATIVE":
        return "medium"
    return "low"


def analyze_text(text: str) -> dict:
    proba = clf.predict_proba([text])[0]
    top = int(proba.argmax())
    doc = nlp(text)
    s = sentiment(text, truncation=True)[0]

    return {
        "category": str(clf.classes_[top]),
        "confidence": round(float(proba[top]), 3),
        "entities": extract_entities(doc),
        "sentiment": {
            "label": s["label"],
            "score": round(float(s["score"]), 3),
        },
        "priority": compute_priority(text, s["label"], float(s["score"])),
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "classes": [str(c) for c in clf.classes_],
        "ner_pipes": nlp.pipe_names,
    }


@app.post("/analyze")
def analyze(ticket: Ticket):
    return analyze_text(ticket.text)


@app.post("/analyze/batch")
def analyze_batch(batch: Batch):
    return {"results": [analyze_text(t) for t in batch.texts]}
