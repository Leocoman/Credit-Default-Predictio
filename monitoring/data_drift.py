import json
from pathlib import Path
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

ROOT = Path(__file__).resolve().parents[1]
reference = pd.read_csv(ROOT / "artifacts/reference_data.csv")
log_path = ROOT / "logs/predictions.jsonl"
if not log_path.exists():
    raise SystemExit("No prediction logs yet. Call the API /predict first.")
rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
current = pd.DataFrame([row["features"] for row in rows])
if len(current) < 20:
    raise SystemExit(f"Need at least 20 logged predictions; currently have {len(current)}.")
report = Report([DataDriftPreset()])
result = report.run(reference_data=reference, current_data=current)
out = ROOT / "reports"
out.mkdir(exist_ok=True)
result.save_html(str(out / "data_drift_report.html"))
print("Drift report saved to reports/data_drift_report.html")
