import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
model = joblib.load(ROOT / "artifacts/credit_default_model.joblib")
metadata = json.loads((ROOT / "artifacts/model_metadata.json").read_text(encoding="utf-8"))
df = pd.read_csv(ROOT / "data/processed/test_data.csv")
target = metadata["target"]
X = df.drop(columns=[target])
y = df[target]
pred = model.predict(X)
proba = model.predict_proba(X)[:, 1]
metrics = {
    "accuracy": accuracy_score(y, pred),
    "precision": precision_score(y, pred, zero_division=0),
    "recall": recall_score(y, pred, zero_division=0),
    "f1": f1_score(y, pred, zero_division=0),
    "roc_auc": roc_auc_score(y, proba),
}
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports/metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print(json.dumps(metrics, indent=2))
