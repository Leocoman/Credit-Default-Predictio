
import json
from pathlib import Path

import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


ROOT = Path(__file__).resolve().parents[1]

PREDICTION_LOG = ROOT / "logs" / "predictions.jsonl"
FEEDBACK_LOG = ROOT / "logs" / "feedback.jsonl"

REPORT_DIR = ROOT / "reports"
OUTPUT_PATH = REPORT_DIR / "feedback_evaluation.json"


def read_jsonl(path):
    if not path.exists():
        raise FileNotFoundError(path)

    records = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    return records


def main():
    predictions = read_jsonl(PREDICTION_LOG)
    feedback = read_jsonl(FEEDBACK_LOG)

    pred_df = pd.DataFrame(predictions)
    feedback_df = pd.DataFrame(feedback)

    if "prediction_id" not in pred_df:
        raise ValueError(
            "Prediction logs do not contain prediction_id. "
            "Only predictions created after the API update "
            "can be evaluated."
        )

    merged = pred_df.merge(
        feedback_df,
        on="prediction_id",
        how="inner"
    )

    if merged.empty:
        raise ValueError(
            "No predictions have confirmed feedback."
        )

    y_true = merged["actual_default"].astype(int)
    y_pred = merged["prediction"].astype(int)
    y_prob = merged["probability_default"].astype(float)

    metrics = {
        "samples": int(len(merged)),
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "precision": float(
            precision_score(
                y_true, y_pred, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_true, y_pred, zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y_true, y_pred, zero_division=0
            )
        ),
        "roc_auc": (
            float(roc_auc_score(y_true, y_prob))
            if y_true.nunique() == 2
            else None
        ),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred
        ).tolist()
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    OUTPUT_PATH.write_text(
        json.dumps(metrics, indent=4),
        encoding="utf-8"
    )

    print(json.dumps(metrics, indent=4))
    print("\nReport saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
