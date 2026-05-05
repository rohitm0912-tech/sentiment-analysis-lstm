"""FastAPI app exposing the trained sentiment model."""

from __future__ import annotations

import os
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

from model import SentimentLSTM
from preprocess import Vocabulary


MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/sentiment_lstm.pt"))

app = FastAPI(title="Deep Learning Sentiment Analysis API")


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text to classify.")


class AnalyzeResponse(BaseModel):
    sentiment: str
    confidence: float


def load_model() -> tuple[SentimentLSTM, Vocabulary, int, float, dict]:
    """Load checkpoint, model architecture, vocabulary, and label mapping."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. Run `python train.py` first."
        )

    checkpoint = torch.load(MODEL_PATH, map_location="cpu")
    vocab = Vocabulary.from_dict(checkpoint["vocab"])
    config = checkpoint["config"]
    model = SentimentLSTM(
        vocab_size=len(vocab.idx_to_token),
        embedding_dim=config["embedding_dim"],
        hidden_dim=config["hidden_dim"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
        pad_idx=vocab.pad_idx,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # JSON serialization turns integer keys into strings, so normalize keys.
    label_map = {int(key): value for key, value in checkpoint["label_map"].items()}
    return model, vocab, config["max_length"], config.get("threshold", 0.5), label_map


try:
    MODEL, VOCAB, MAX_LENGTH, THRESHOLD, LABEL_MAP = load_model()
except FileNotFoundError:
    MODEL = None
    VOCAB = None
    MAX_LENGTH = 256
    THRESHOLD = 0.5
    LABEL_MAP = {0: "negative", 1: "positive"}


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": MODEL is not None}


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(payload: AnalyzeRequest) -> AnalyzeResponse:
    if MODEL is None or VOCAB is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model is not available. Train it first with `python train.py`.",
        )

    if not payload.text.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Text must not be empty or whitespace only.",
        )

    input_ids = torch.tensor([VOCAB.encode(payload.text, max_length=MAX_LENGTH)], dtype=torch.long)
    with torch.no_grad():
        logit = MODEL(input_ids)
        positive_probability = torch.sigmoid(logit).item()
        predicted_class = 1 if positive_probability >= THRESHOLD else 0
        confidence = (
            positive_probability
            if predicted_class == 1
            else 1.0 - positive_probability
        )

    return AnalyzeResponse(
        sentiment=LABEL_MAP[predicted_class],
        confidence=round(float(confidence), 4),
    )
