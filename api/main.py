import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from prometheus_fastapi_instrumentator import Instrumentator

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.getenv("MODEL_PATH", BASE_DIR / "artifacts/credit_default_model.joblib"))
REFERENCE_PATH = BASE_DIR / "artifacts/reference_data.csv"
METADATA_PATH = BASE_DIR / "artifacts/model_metadata.json"
LOG_PATH = Path(os.getenv("PREDICTION_LOG", BASE_DIR / "logs/predictions.jsonl"))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("credit-default-api")

for path in (MODEL_PATH, REFERENCE_PATH, METADATA_PATH):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

model = joblib.load(MODEL_PATH)
metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
reference = pd.read_csv(REFERENCE_PATH)
FEATURES = list(reference.columns)

app = FastAPI(title="Credit Default Prediction API", version="1.0.0")
Instrumentator().instrument(app).expose(app, endpoint="/metrics")

class PredictionRequest(BaseModel):
    features: dict[str, float]

class PredictionResponse(BaseModel):
    prediction: int
    label: str
    probability_default: float
    model_version: str
    timestamp: str

def append_prediction_log(payload):
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as file:
        file.write(json.dumps(payload, ensure_ascii=False) + "\n")

@app.get("/")
def root():
    return {"service": "credit-default-prediction", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "ok", "model": metadata.get("model", "unknown")}

@app.get("/schema")
def schema():
    return {"features": FEATURES, "target": metadata.get("target")}

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    missing = sorted(set(FEATURES) - set(request.features))
    extra = sorted(set(request.features) - set(FEATURES))
    if missing:
        raise HTTPException(status_code=422, detail={"missing_features": missing})
    if extra:
        raise HTTPException(status_code=422, detail={"unexpected_features": extra})

    try:
        row = pd.DataFrame([[request.features[c] for c in FEATURES]], columns=FEATURES)
        probability = float(model.predict_proba(row)[0, 1])
        prediction = int(probability >= 0.5)
        timestamp = datetime.now(timezone.utc).isoformat()
        result = {
            "prediction": prediction,
            "label": "default" if prediction == 1 else "no_default",
            "probability_default": probability,
            "model_version": "dz1-random-forest",
            "timestamp": timestamp,
        }
        append_prediction_log({**result, "features": request.features})
        return result
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed") from exc
