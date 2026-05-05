# Deep Learning Sentiment Analysis API

PyTorch LSTM binary sentiment classifier trained on the public IMDB dataset and served with FastAPI.

## Files

- `preprocess.py`: text cleaning, tokenization, vocabulary building, and sequence encoding
- `model.py`: embedding + bidirectional LSTM model that emits one binary classification logit
- `train.py`: dataset loading, training, metrics, and model checkpoint saving
- `main.py`: FastAPI app with `POST /analyze`
- `requirements.txt`: Python dependencies

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train

Full IMDB training:

```bash
python train.py
```

Quick smoke training:

```bash
python train.py --epochs 1 --max-train-samples 1000 --max-test-samples 300
```

The model is saved to `artifacts/sentiment_lstm.pt`.

Training uses `BCEWithLogitsLoss`, and predictions use `sigmoid(logit) >= 0.5`.

## Run API

```bash
uvicorn main:app --reload
```

Request:

```bash
curl -X POST http://127.0.0.1:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"text":"This movie was beautifully acted and very moving."}'
```

Response:

```json
{
  "sentiment": "positive",
  "confidence": 0.91
}
```
