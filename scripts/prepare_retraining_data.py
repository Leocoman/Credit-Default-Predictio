
from pathlib import Path
import json
import logging

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

PREDICTIONS_FILE = ROOT / "logs" / "predictions.jsonl"
FEEDBACK_FILE = ROOT / "logs" / "feedback.jsonl"
REFERENCE_FILE = ROOT / "artifacts" / "reference_data.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "new_labeled_data.csv"
REPORT_FILE = ROOT / "reports" / "retraining_data_report.json"

TARGET_COLUMN = "default payment next month"

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)


def read_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file, ignoring blank lines and reporting invalid lines."""
    records = []

    if not path.exists():
        logger.warning("File does not exist: %s", path)
        return records

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
                if isinstance(record, dict):
                    records.append(record)
                else:
                    logger.warning(
                        "Ignoring non-object record at %s:%s",
                        path.name,
                        line_number
                    )
            except json.JSONDecodeError:
                logger.warning(
                    "Invalid JSON at %s:%s",
                    path.name,
                    line_number
                )

    return records


def main():
    logger.info("Preparing labeled retraining dataset.")

    if not REFERENCE_FILE.exists():
        raise FileNotFoundError(
            f"Reference data not found: {REFERENCE_FILE}"
        )

    reference = pd.read_csv(REFERENCE_FILE)
    feature_columns = list(reference.columns)

    if not feature_columns:
        raise ValueError("No feature columns found in reference_data.csv")

    predictions = read_jsonl(PREDICTIONS_FILE)
    feedback = read_jsonl(FEEDBACK_FILE)

    if not predictions:
        logger.warning("No prediction records found.")
        return

    if not feedback:
        logger.warning("No feedback records found.")
        return

    # Keep only predictions with a valid, unique prediction_id.
    prediction_map = {}

    for record in predictions:
        prediction_id = record.get("prediction_id")
        features = record.get("features")

        if not prediction_id or not isinstance(features, dict):
            continue

        if prediction_id in prediction_map:
            logger.warning(
                "Duplicate prediction_id in prediction log: %s",
                prediction_id
            )
            continue

        prediction_map[prediction_id] = record

    rows = []
    used_feedback_ids = set()
    invalid_feedback = 0
    unmatched_feedback = 0
    duplicate_feedback = 0

    for item in feedback:
        prediction_id = item.get("prediction_id")
        actual_default = item.get("actual_default")

        if not prediction_id:
            invalid_feedback += 1
            continue

        if prediction_id in used_feedback_ids:
            duplicate_feedback += 1
            continue

        used_feedback_ids.add(prediction_id)

        prediction_record = prediction_map.get(prediction_id)

        if prediction_record is None:
            unmatched_feedback += 1
            continue

        try:
            actual_default = int(actual_default)
        except (TypeError, ValueError):
            invalid_feedback += 1
            continue

        if actual_default not in (0, 1):
            invalid_feedback += 1
            continue

        features = prediction_record.get("features", {})

        if not all(column in features for column in feature_columns):
            invalid_feedback += 1
            continue

        row = {}

        try:
            for column in feature_columns:
                value = float(features[column])

                if pd.isna(value):
                    raise ValueError(f"Missing value in {column}")

                row[column] = value

        except (TypeError, ValueError):
            invalid_feedback += 1
            continue

        row[TARGET_COLUMN] = actual_default
        rows.append(row)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    result = pd.DataFrame(
        rows,
        columns=feature_columns + [TARGET_COLUMN]
    )

    # Remove repeated rows while preserving the first occurrence.
    if not result.empty:
        result = result.drop_duplicates()

    result.to_csv(OUTPUT_FILE, index=False)

    class_distribution = {}
    if not result.empty:
        class_distribution = {
            str(int(label)): int(count)
            for label, count in
            result[TARGET_COLUMN].value_counts().sort_index().items()
        }

    report = {
        "total_prediction_records": len(predictions),
        "valid_prediction_ids": len(prediction_map),
        "total_feedback_records": len(feedback),
        "labeled_records": int(len(result)),
        "invalid_feedback_records": invalid_feedback,
        "unmatched_feedback_records": unmatched_feedback,
        "duplicate_feedback_records": duplicate_feedback,
        "feature_count": len(feature_columns),
        "target_column": TARGET_COLUMN,
        "class_distribution": class_distribution,
        "output_file": str(OUTPUT_FILE.relative_to(ROOT))
    }

    with REPORT_FILE.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    logger.info("Dataset successfully generated.")
    logger.info("Total labeled records: %s", len(result))
    logger.info("Class distribution: %s", class_distribution)
    logger.info("Invalid feedback: %s", invalid_feedback)
    logger.info("Unmatched feedback: %s", unmatched_feedback)
    logger.info("Duplicate feedback: %s", duplicate_feedback)
    logger.info("Output: %s", OUTPUT_FILE)
    logger.info("Report: %s", REPORT_FILE)


if __name__ == "__main__":
    main()
