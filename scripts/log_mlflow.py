
from pathlib import Path
import json
import logging

import mlflow


ROOT = Path(__file__).resolve().parents[1]

MODEL_FILE = ROOT / "artifacts" / "credit_default_model.joblib"
METADATA_FILE = ROOT / "artifacts" / "model_metadata.json"
METRICS_FILE = ROOT / "reports" / "final_metrics.json"

MLFLOW_DB = ROOT / "mlflow.db"
TRACKING_URI = f"sqlite:///{MLFLOW_DB.as_posix()}"

EXPERIMENT_NAME = "Credit-Default-Prediction"

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def main():
    if not MODEL_FILE.exists():
        raise FileNotFoundError(MODEL_FILE)

    metadata = load_json(METADATA_FILE)
    metrics = load_json(METRICS_FILE)

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(
        run_name="dz1-random-forest-final-evaluation"
    ) as run:

        params = {
            "model_name": metadata.get(
                "model_name",
                "dz1-random-forest"
            ),
            "model_version": metadata.get(
                "model_version",
                metadata.get("version", "original")
            ),
            "algorithm": metadata.get(
                "algorithm",
                "RandomForestClassifier"
            ),
            "dataset": "UCI Default of Credit Card Clients",
            "evaluation_samples": metrics.get("samples", 0),
            "feature_count": metrics.get("features", 23),
            "evaluation_type": "final_holdout"
        }

        # MLflow parameters must be scalar values.
        mlflow.log_params({
            key: str(value)
            for key, value in params.items()
            if value is not None
        })

        metric_names = [
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc"
        ]

        valid_metrics = {}

        for name in metric_names:
            value = metrics.get(name)

            if value is not None:
                valid_metrics[name] = float(value)

        if valid_metrics:
            mlflow.log_metrics(valid_metrics)

        mlflow.set_tags({
            "project": "Credit_Default_MLOps",
            "model_origin": "Homework 1",
            "model_role": "production_baseline",
            "training_type": "original_model",
            "evaluation_status": "completed"
        })

        mlflow.log_artifact(str(MODEL_FILE))
        mlflow.log_artifact(str(METADATA_FILE))
        mlflow.log_artifact(str(METRICS_FILE))

        logger.info("MLflow run successfully recorded.")
        logger.info("Run ID: %s", run.info.run_id)
        logger.info("Experiment: %s", EXPERIMENT_NAME)
        logger.info("Tracking URI: %s", TRACKING_URI)
        logger.info("Metrics: %s", valid_metrics)


if __name__ == "__main__":
    main()
