from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
RECOVERY = ROOT / "recovery"

FILES = {
    "artifacts/credit_default_model.joblib":
        "artifacts/credit_default_model.joblib",

    "artifacts/model_metadata.json":
        "artifacts/model_metadata.json",

    "artifacts/reference_data.csv":
        "artifacts/reference_data.csv",

    "data/processed/test_data.csv":
        "data/processed/test_data.csv",
}

for source, destination in FILES.items():
    source_path = RECOVERY / source
    destination_path = ROOT / destination

    if not source_path.exists():
        raise FileNotFoundError(
            f"Recovery file not found: {source_path}"
        )

    destination_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    shutil.copy2(source_path, destination_path)

    print(f"Restored: {destination}")

print("All artifacts restored successfully.")