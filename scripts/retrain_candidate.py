
from pathlib import Path
from datetime import datetime, timezone
import json
import logging
import shutil

import joblib
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


ROOT = Path(__file__).resolve().parents[1]

MODEL_FILE = ROOT / "artifacts" / "credit_default_model.joblib"
METADATA_FILE = ROOT / "artifacts" / "model_metadata.json"

NEW_DATA_FILE = ROOT / "data" / "processed" / "new_labeled_data.csv"
TEST_DATA_FILE = ROOT / "data" / "processed" / "test_data.csv"
REFERENCE_FILE = ROOT / "artifacts" / "reference_data.csv"

POLICY_FILE = ROOT / "monitoring" / "retraining_policy.json"

CANDIDATE_FILE = ROOT / "artifacts" / "candidate_model.joblib"
CANDIDATE_METADATA_FILE = ROOT / "artifacts" / "candidate_metadata.json"
REPORT_FILE = ROOT / "reports" / "retraining_report.json"

TARGET = "default payment next month"

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


def calculate_metrics(model, X, y) -> dict:
    predictions = model.predict(X)

    probabilities = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)[:, 1]

    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "precision": float(
            precision_score(y, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(y, predictions, zero_division=0)
        ),
        "roc_auc": (
            float(roc_auc_score(y, probabilities))
            if probabilities is not None and y.nunique() == 2
            else None
        )
    }


def main():
    logger.info("Starting controlled candidate retraining.")

    required_files = [
        MODEL_FILE,
        METADATA_FILE,
        NEW_DATA_FILE,
        TEST_DATA_FILE,
        REFERENCE_FILE,
        POLICY_FILE
    ]

    missing = [str(path) for path in required_files if not path.exists()]

    if missing:
        raise FileNotFoundError(
            "Required files are missing:\n" + "\n".join(missing)
        )

    policy = load_json(POLICY_FILE)
    metadata = load_json(METADATA_FILE)

    minimum_samples = int(
        policy.get("minimum_labeled_samples", 1000)
    )
    minimum_per_class = int(
        policy.get("minimum_samples_per_class", 200)
    )
    minimum_classes = int(policy.get("minimum_classes", 2))

    quality_policy = policy.get("quality_gates", {})

    new_data = pd.read_csv(NEW_DATA_FILE)
    test_data = pd.read_csv(TEST_DATA_FILE)
    reference_data = pd.read_csv(REFERENCE_FILE)

    if TARGET not in new_data.columns:
        raise ValueError(f"Target column missing from new data: {TARGET}")

    if TARGET not in test_data.columns:
        raise ValueError(f"Target column missing from test data: {TARGET}")

    feature_columns = list(reference_data.columns)

    missing_new = [
        column for column in feature_columns
        if column not in new_data.columns
    ]

    missing_test = [
        column for column in feature_columns
        if column not in test_data.columns
    ]

    if missing_new or missing_test:
        raise ValueError(
            f"Missing features. New data: {missing_new}; "
            f"test data: {missing_test}"
        )

    new_data = new_data.dropna(
        subset=feature_columns + [TARGET]
    ).copy()

    new_data[TARGET] = new_data[TARGET].astype(int)

    if not new_data[TARGET].isin([0, 1]).all():
        raise ValueError("Target must contain only 0 and 1.")

    class_counts = {
        str(int(label)): int(count)
        for label, count in
        new_data[TARGET].value_counts().sort_index().items()
    }

    logger.info("Labeled samples: %s", len(new_data))
    logger.info("Class distribution: %s", class_counts)

    if len(new_data) < minimum_samples:
        raise ValueError(
            f"Insufficient labeled data: {len(new_data)}. "
            f"Required: {minimum_samples}. "
            "Candidate training was not started."
        )

    if new_data[TARGET].nunique() < minimum_classes:
        raise ValueError(
            f"Insufficient number of classes. "
            f"Required: {minimum_classes}."
        )

    for label in (0, 1):
        count = int((new_data[TARGET] == label).sum())

        if count < minimum_per_class:
            raise ValueError(
                f"Class {label} has {count} samples; "
                f"minimum required is {minimum_per_class}."
            )

    X_new = new_data[feature_columns]
    y_new = new_data[TARGET]

    X_test = test_data[feature_columns]
    y_test = test_data[TARGET].astype(int)

    logger.info("Loading production model.")
    production_model = joblib.load(MODEL_FILE)

    logger.info("Evaluating production model on fixed holdout.")
    production_metrics = calculate_metrics(
        production_model,
        X_test,
        y_test
    )

    logger.info("Cloning production model architecture.")
    candidate_model = clone(production_model)

    logger.info("Training candidate model using labeled feedback.")
    candidate_model.fit(X_new, y_new)

    logger.info("Evaluating candidate on the same holdout.")
    candidate_metrics = calculate_metrics(
        candidate_model,
        X_test,
        y_test
    )

    max_auc_drop = float(
        quality_policy.get("max_roc_auc_drop", 0.01)
    )
    max_recall_drop = float(
        quality_policy.get("max_recall_drop", 0.03)
    )
    max_f1_drop = float(
        quality_policy.get("max_f1_drop", 0.02)
    )

    comparisons = {
        "roc_auc": {
            "production": production_metrics["roc_auc"],
            "candidate": candidate_metrics["roc_auc"],
            "maximum_allowed_drop": max_auc_drop
        },
        "recall": {
            "production": production_metrics["recall"],
            "candidate": candidate_metrics["recall"],
            "maximum_allowed_drop": max_recall_drop
        },
        "f1": {
            "production": production_metrics["f1"],
            "candidate": candidate_metrics["f1"],
            "maximum_allowed_drop": max_f1_drop
        }
    }

    checks = {}

    for metric, maximum_drop in (
        ("roc_auc", max_auc_drop),
        ("recall", max_recall_drop),
        ("f1", max_f1_drop)
    ):
        production_value = production_metrics[metric]
        candidate_value = candidate_metrics[metric]

        if production_value is None or candidate_value is None:
            checks[metric] = False
        else:
            checks[metric] = (
                candidate_value >= production_value - maximum_drop
            )

    passed = all(checks.values())

    status = (
        "APPROVED_FOR_MANUAL_REVIEW"
        if passed
        else "REJECTED"
    )

    timestamp = datetime.now(timezone.utc).isoformat()

    candidate_version = (
        "candidate-" + datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    )

    # Save the candidate separately. Production is not modified here.
    CANDIDATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(candidate_model, CANDIDATE_FILE)

    candidate_metadata = {
        "model_name": metadata.get(
            "model_name",
            "dz1-random-forest"
        ),
        "model_version": candidate_version,
        "created_at": timestamp,
        "training_samples": int(len(new_data)),
        "feature_count": len(feature_columns),
        "target_column": TARGET,
        "training_source": "labeled prediction feedback",
        "status": status
    }

    save_json(
        CANDIDATE_METADATA_FILE,
        candidate_metadata
    )

    report = {
        "status": status,
        "created_at": timestamp,
        "candidate_model": str(
            CANDIDATE_FILE.relative_to(ROOT)
        ),
        "candidate_metadata": str(
            CANDIDATE_METADATA_FILE.relative_to(ROOT)
        ),
        "training_samples": int(len(new_data)),
        "class_distribution": class_counts,
        "holdout_samples": int(len(test_data)),
        "production_metrics": production_metrics,
        "candidate_metrics": candidate_metrics,
        "quality_checks": checks,
        "comparisons": comparisons,
        "manual_approval_required": bool(
            policy.get("promotion", {}).get(
                "require_manual_approval", True
            )
        )
    }

    save_json(REPORT_FILE, report)

    logger.info("Candidate training completed.")
    logger.info("Status: %s", status)
    logger.info("Production metrics: %s", production_metrics)
    logger.info("Candidate metrics: %s", candidate_metrics)
    logger.info("Quality checks: %s", checks)
    logger.info("Report: %s", REPORT_FILE)

    if not passed:
        logger.warning(
            "Candidate did not pass all quality gates. "
            "Production model remains unchanged."
        )


if __name__ == "__main__":
    main()
