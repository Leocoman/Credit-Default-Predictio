from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
required = [
    ROOT / "artifacts/credit_default_model.joblib",
    ROOT / "artifacts/model_metadata.json",
    ROOT / "artifacts/reference_data.csv",
    ROOT / "data/processed/test_data.csv",
]
for path in required:
    if not path.exists():
        raise FileNotFoundError(path)
metadata = json.loads((ROOT / "artifacts/model_metadata.json").read_text(encoding="utf-8"))
reference = pd.read_csv(ROOT / "artifacts/reference_data.csv")
test = pd.read_csv(ROOT / "data/processed/test_data.csv")
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports/artifacts_validated.txt").write_text(
    f"Model: {metadata.get('model')}\nReference rows: {len(reference)}\nTest rows: {len(test)}\n",
    encoding="utf-8",
)
print("Artifacts validated.")
