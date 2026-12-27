import json
from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
TEST = ROOT / "data/processed/test_data.csv"
metadata = json.loads((ART / "model_metadata.json").read_text(encoding="utf-8"))
model = joblib.load(ART / "credit_default_model.joblib")
df = pd.read_csv(TEST)
target = metadata["target"]
X, y = df.drop(columns=[target]), df[target]
pred, proba = model.predict(X), model.predict_proba(X)[:, 1]
metrics = {
    "accuracy": float(accuracy_score(y, pred)),
    "precision": float(precision_score(y, pred, zero_division=0)),
    "recall": float(recall_score(y, pred, zero_division=0)),
    "f1": float(f1_score(y, pred, zero_division=0)),
    "roc_auc": float(roc_auc_score(y, proba)),
}
db_path = (ROOT / "mlflow.db").resolve()
mlflow.set_tracking_uri(f"sqlite:///{db_path.as_posix()}")
mlflow.set_experiment("credit-default-prediction")
trusted_types = [
    "imblearn.over_sampling._random_over_sampler.RandomOverSampler",
    "imblearn.pipeline.Pipeline",
    "numpy.dtype",
    "sklearn.compose._column_transformer._RemainderColsList",
    "sklearn.tree._tree.Tree",
]
with mlflow.start_run(run_name="dz1-random-forest-baseline") as run:
    if isinstance(metadata.get("best_params"), dict):
        mlflow.log_params({k: str(v) for k, v in metadata["best_params"].items()})
    mlflow.log_param("model_type", metadata.get("model", "RandomForestClassifier"))
    mlflow.log_param("dataset", metadata.get("dataset", "UCI Default of Credit Card Clients"))
    mlflow.log_metrics(metrics)
    if metadata.get("best_cv_roc_auc") is not None:
        mlflow.log_metric("cv_roc_auc", float(metadata["best_cv_roc_auc"]))
    mlflow.log_dict(metadata, "model_metadata.json")
    mlflow.log_artifact(str(ART / "reference_data.csv"), artifact_path="data")
    mlflow.log_artifact(str(TEST), artifact_path="data")
    mlflow.sklearn.log_model(
        sk_model=model,
        name="credit_default_model",
        skops_trusted_types=trusted_types,
    )
    print("MLflow run:", run.info.run_id)
    print("Metrics:", metrics)
