
from pathlib import Path
import json
import logging
import sys

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_FILE = ROOT / "artifacts" / "credit_default_model.joblib"
TEST_FILE = ROOT / "data" / "processed" / "test_data.csv"
METADATA_FILE = ROOT / "artifacts" / "model_metadata.json"

REPORT_DIR = ROOT / "reports"
OUTPUT_FILE = REPORT_DIR / "final_metrics.json"

TARGET = "default payment next month"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# ============================================================
# LOAD DATA
# ============================================================

def load_test_data():
    logger.info("Loading test dataset: %s", TEST_FILE)

    if not TEST_FILE.exists():
        raise FileNotFoundError(
            f"Test dataset not found: {TEST_FILE}"
        )

    data = pd.read_csv(TEST_FILE)

    if TARGET not in data.columns:
        raise ValueError(
            f"Target column '{TARGET}' not found in test dataset."
        )

    X_test = data.drop(columns=[TARGET])
    y_test = data[TARGET].astype(int)

    if X_test.empty:
        raise ValueError("Test dataset has no feature columns.")

    if y_test.nunique() < 2:
        logger.warning(
            "Test target contains only one class. ROC-AUC cannot be calculated."
        )

    logger.info("Test samples: %s", len(data))
    logger.info("Feature count: %s", len(X_test.columns))

    return X_test, y_test


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():
    logger.info("Loading trained model: %s", MODEL_FILE)

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_FILE}"
        )

    model = joblib.load(MODEL_FILE)

    logger.info("Model loaded successfully.")

    return model


# ============================================================
# EVALUATE MODEL
# ============================================================

def evaluate_model(model, X_test, y_test):

    logger.info("Generating predictions...")

    predictions = model.predict(X_test)

    probabilities = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X_test)

        # Select the probability column corresponding to class 1.
        if hasattr(model, "classes_"):
            classes = list(model.classes_)

            if 1 in classes:
                positive_index = classes.index(1)
                probabilities = probabilities[:, positive_index]
            else:
                probabilities = None
        else:
            probabilities = probabilities[:, 1]

    logger.info("Calculating final metrics...")

    roc_auc = None

    if probabilities is not None and y_test.nunique() == 2:
        roc_auc = float(
            roc_auc_score(y_test, probabilities)
        )

    metrics = {
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "precision": float(
            precision_score(
                y_test,
                predictions,
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_test,
                predictions,
                zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y_test,
                predictions,
                zero_division=0
            )
        ),
        "roc_auc": roc_auc,
        "samples": int(len(y_test)),
        "features": int(X_test.shape[1]),
        "class_distribution": {
            str(int(label)): int(count)
            for label, count in
            y_test.value_counts().sort_index().items()
        },
        "confusion_matrix": confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        ).tolist()
    }

    return metrics


# ============================================================
# SAVE RESULTS
# ============================================================

def save_metrics(metrics):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_file = OUTPUT_FILE.with_suffix(".json.tmp")

    with temporary_file.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            metrics,
            file,
            indent=4,
            ensure_ascii=False
        )

    temporary_file.replace(OUTPUT_FILE)

    logger.info("Metrics successfully saved.")
    logger.info("Output file: %s", OUTPUT_FILE)


# ============================================================
# MAIN
# ============================================================

def main():

    logger.info("=" * 60)
    logger.info("CREDIT DEFAULT MODEL - FINAL EVALUATION")
    logger.info("=" * 60)

    try:
        X_test, y_test = load_test_data()

        model = load_model()

        metrics = evaluate_model(
            model,
            X_test,
            y_test
        )

        save_metrics(metrics)

        logger.info("=" * 60)
        logger.info("FINAL METRICS")
        logger.info("=" * 60)

        for name, value in metrics.items():
            logger.info("%s: %s", name, value)

        logger.info("=" * 60)
        logger.info("EVALUATION COMPLETED SUCCESSFULLY")
        logger.info("=" * 60)

    except Exception:
        logger.exception("Evaluation failed.")
        sys.exit(1)


if __name__ == "__main__":
    main()
