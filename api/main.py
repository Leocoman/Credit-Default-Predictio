
import json
import logging
import os
import math
import uuid

from pathlib import Path
from datetime import datetime, timezone

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from prometheus_fastapi_instrumentator import Instrumentator


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = Path(
    os.getenv(
        "MODEL_PATH",
        str(BASE_DIR / "artifacts" / "credit_default_model.joblib")
    )
)

REFERENCE_PATH = BASE_DIR / "artifacts" / "reference_data.csv"

METADATA_PATH = BASE_DIR / "artifacts" / "model_metadata.json"

LOG_PATH = Path(
    os.getenv(
        "PREDICTION_LOG",
        str(BASE_DIR / "logs" / "predictions.jsonl")
    )
)

FEEDBACK_LOG_PATH = Path(
    os.getenv(
        "FEEDBACK_LOG",
        str(BASE_DIR / "logs" / "feedback.jsonl")
    )
)

MODEL_VERSION = "dz1-random-forest"

DECISION_THRESHOLD = 0.5


# ============================================================
# 2. LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger("credit-default-api")


# ============================================================
# 3. LOAD MODEL AND ARTIFACTS
# ============================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

if not METADATA_PATH.exists():
    raise FileNotFoundError(
        f"Model metadata not found: {METADATA_PATH}"
    )

if not REFERENCE_PATH.exists():
    raise FileNotFoundError(
        f"Reference data not found: {REFERENCE_PATH}"
    )


model = joblib.load(MODEL_PATH)

metadata = json.loads(
    METADATA_PATH.read_text(encoding="utf-8")
)

reference = pd.read_csv(REFERENCE_PATH)

FEATURES = list(reference.columns)

if not FEATURES:
    raise ValueError("Reference data has no features.")

if not hasattr(model, "predict_proba"):
    raise ValueError(
        "Loaded model does not support predict_proba()."
    )

logger.info("Model loaded successfully: %s", MODEL_VERSION)
logger.info("Model class: %s", type(model).__name__)
logger.info("Features loaded: %s", len(FEATURES))


# ============================================================
# 4. FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Credit Default Prediction API",
    description=(
        "MLOps service for credit default prediction, "
        "prediction monitoring and real-world feedback."
    ),
    version="2.0.0"
)


# ============================================================
# 5. PROMETHEUS INSTRUMENTATION
# ============================================================

Instrumentator().instrument(app).expose(
    app,
    endpoint="/metrics"
)


# ============================================================
# 6. PYDANTIC SCHEMAS
# ============================================================

class PredictionRequest(BaseModel):
    features: dict[str, float]


class PredictionResponse(BaseModel):
    prediction_id: str
    prediction: int
    label: str
    probability_default: float
    model_version: str
    timestamp: str


class FeedbackRequest(BaseModel):
    prediction_id: str

    actual_default: int = Field(
        ge=0,
        le=1,
        description="Actual outcome: 1 = default, 0 = no default"
    )


# ============================================================
# 7. JSONL LOGGING FUNCTIONS
# ============================================================

def append_jsonl(path: Path, payload: dict):
    """
    Append one JSON record to a JSONL file.
    """

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open("a", encoding="utf-8") as file:
        file.write(
            json.dumps(
                payload,
                ensure_ascii=False,
                allow_nan=False
            ) + "\n"
        )


def append_prediction_log(payload: dict):
    """
    Store prediction, probability, model version,
    timestamp and input features.
    """

    append_jsonl(
        LOG_PATH,
        payload
    )


def append_feedback_log(payload: dict):
    """
    Store confirmed real-world outcomes.
    """

    append_jsonl(
        FEEDBACK_LOG_PATH,
        payload
    )


def find_prediction(prediction_id: str):
    """
    Find an existing prediction by its unique ID.
    """

    if not LOG_PATH.exists():
        return None

    with LOG_PATH.open("r", encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                continue

            try:
                record = json.loads(line)

            except json.JSONDecodeError:
                logger.warning(
                    "Invalid JSON record in prediction log."
                )
                continue

            if record.get("prediction_id") == prediction_id:
                return record

    return None


def feedback_already_exists(prediction_id: str):
    """
    Prevent duplicate feedback for the same prediction.
    """

    if not FEEDBACK_LOG_PATH.exists():
        return False

    with FEEDBACK_LOG_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            if not line.strip():
                continue

            try:
                record = json.loads(line)

            except json.JSONDecodeError:
                continue

            if record.get("prediction_id") == prediction_id:
                return True

    return False


# ============================================================
# 8. HEALTH ENDPOINT
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "ok",
        "model": metadata.get(
            "model",
            type(model).__name__
        ),
        "model_version": MODEL_VERSION,
        "features": len(FEATURES)
    }


# ============================================================
# 9. SCHEMA ENDPOINT
# ============================================================

@app.get("/schema")
def schema():

    return {
        "features": FEATURES,
        "target": metadata.get("target"),
        "model_version": MODEL_VERSION,
        "decision_threshold": DECISION_THRESHOLD
    }


# ============================================================
# 10. PREDICTION ENDPOINT
# ============================================================

@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(request: PredictionRequest):

    # Validate missing and unexpected features.

    missing = sorted(
        set(FEATURES) - set(request.features)
    )

    extra = sorted(
        set(request.features) - set(FEATURES)
    )

    if missing:

        raise HTTPException(
            status_code=422,
            detail={
                "missing_features": missing
            }
        )

    if extra:

        raise HTTPException(
            status_code=422,
            detail={
                "unexpected_features": extra
            }
        )

    try:

        # Preserve the feature order used during training.

        feature_values = [
            request.features[column]
            for column in FEATURES
        ]

        if not all(
            math.isfinite(value)
            for value in feature_values
        ):
            raise HTTPException(
                status_code=422,
                detail="Features must contain finite numeric values."
            )

        row = pd.DataFrame(
            [feature_values],
            columns=FEATURES
        )

        # Model inference.

        probability = float(
            model.predict_proba(row)[0, 1]
        )

        prediction = int(
            probability >= DECISION_THRESHOLD
        )

        timestamp = datetime.now(
            timezone.utc
        ).isoformat()

        # Unique ID for future feedback association.

        prediction_id = str(uuid.uuid4())

        # API response.

        result = {
            "prediction_id": prediction_id,
            "prediction": prediction,
            "label": (
                "default"
                if prediction == 1
                else "no_default"
            ),
            "probability_default": probability,
            "model_version": MODEL_VERSION,
            "timestamp": timestamp
        }

        # Save complete prediction record.

        prediction_record = {
            **result,
            "features": request.features
        }

        append_prediction_log(
            prediction_record
        )

        logger.info(
            "Prediction completed: id=%s prediction=%s probability=%.4f",
            prediction_id,
            prediction,
            probability
        )

        return result

    except HTTPException:
        raise

    except Exception as exc:

        logger.exception(
            "Prediction failed"
        )

        raise HTTPException(
            status_code=500,
            detail="Prediction failed"
        ) from exc


# ============================================================
# 11. FEEDBACK ENDPOINT
# ============================================================

@app.post("/feedback")
def receive_feedback(request: FeedbackRequest):

    prediction_id = request.prediction_id

    # Verify that the prediction exists.

    original_prediction = find_prediction(
        prediction_id
    )

    if original_prediction is None:

        raise HTTPException(
            status_code=404,
            detail="Prediction ID not found."
        )

    # Prevent duplicate feedback.

    if feedback_already_exists(prediction_id):

        raise HTTPException(
            status_code=409,
            detail="Feedback already registered for this prediction."
        )

    # Save confirmed real-world outcome.

    feedback_record = {
        "prediction_id": prediction_id,
        "actual_default": request.actual_default,
        "model_version": original_prediction.get(
            "model_version"
        ),
        "observed_at": datetime.now(
            timezone.utc
        ).isoformat()
    }

    try:

        append_feedback_log(
            feedback_record
        )

        logger.info(
            "Feedback registered: id=%s actual_default=%s",
            prediction_id,
            request.actual_default
        )

        return {
            "status": "feedback_registered",
            "prediction_id": prediction_id,
            "actual_default": request.actual_default
        }

    except Exception as exc:

        logger.exception(
            "Feedback registration failed"
        )

        raise HTTPException(
            status_code=500,
            detail="Could not register feedback."
        ) from exc


# ============================================================
# 12. FEEDBACK STATISTICS ENDPOINT
# ============================================================

@app.get("/feedback/stats")
def feedback_stats():

    if not FEEDBACK_LOG_PATH.exists():

        return {
            "total_feedback": 0,
            "default": 0,
            "no_default": 0
        }

    records = []

    with FEEDBACK_LOG_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            if not line.strip():
                continue

            try:
                records.append(
                    json.loads(line)
                )

            except json.JSONDecodeError:
                continue

    total = len(records)

    defaults = sum(
        1
        for record in records
        if record.get("actual_default") == 1
    )

    no_defaults = sum(
        1
        for record in records
        if record.get("actual_default") == 0
    )

    return {
        "total_feedback": total,
        "default": defaults,
        "no_default": no_defaults
    }


# ============================================================
# 13. ROOT ENDPOINT
# ============================================================

@app.get("/")
def root():

    return {
        "application": "Credit Default MLOps API",
        "version": "2.0.0",
        "status": "running",
        "endpoints": {
            "health": "/health",
            "schema": "/schema",
            "prediction": "/predict",
            "feedback": "/feedback",
            "feedback_stats": "/feedback/stats",
            "metrics": "/metrics",
            "documentation": "/docs"
        }
    }
