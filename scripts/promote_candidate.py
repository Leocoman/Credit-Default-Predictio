
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import logging
import os
import shutil


ROOT = Path(__file__).resolve().parents[1]

CANDIDATE_FILE = ROOT / "artifacts" / "candidate_model.joblib"
CANDIDATE_METADATA_FILE = ROOT / "artifacts" / "candidate_metadata.json"

PRODUCTION_FILE = ROOT / "artifacts" / "credit_default_model.joblib"
PRODUCTION_METADATA_FILE = ROOT / "artifacts" / "model_metadata.json"

REPORT_FILE = ROOT / "reports" / "retraining_report.json"
BACKUP_DIR = ROOT / "artifacts" / "backups"

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def atomic_write_json(path: Path, data: dict):
    temporary = path.with_suffix(path.suffix + ".tmp")

    with temporary.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)

    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(
        description="Promote an approved candidate model."
    )
    parser.add_argument(
        "--approve",
        action="store_true",
        help="Explicitly approve candidate promotion."
    )
    args = parser.parse_args()

    if not args.approve:
        raise SystemExit(
            "Promotion blocked. Run with --approve after reviewing "
            "the candidate report."
        )

    required = [
        CANDIDATE_FILE,
        CANDIDATE_METADATA_FILE,
        PRODUCTION_FILE,
        PRODUCTION_METADATA_FILE,
        REPORT_FILE
    ]

    missing = [str(path) for path in required if not path.exists()]

    if missing:
        raise FileNotFoundError(
            "Required files are missing:\n" + "\n".join(missing)
        )

    report = load_json(REPORT_FILE)
    candidate_metadata = load_json(CANDIDATE_METADATA_FILE)
    production_metadata = load_json(PRODUCTION_METADATA_FILE)

    if report.get("status") != "APPROVED_FOR_MANUAL_REVIEW":
        raise RuntimeError(
            "Candidate failed quality gates or has not been evaluated. "
            "Production model was not changed."
        )

    if candidate_metadata.get("status") != "APPROVED_FOR_MANUAL_REVIEW":
        raise RuntimeError(
            "Candidate metadata does not authorize promotion."
        )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    BACKUP_DIR.mkdir(parents=True, exist_ok=True)

    model_backup = BACKUP_DIR / (
        f"credit_default_model_{timestamp}.joblib"
    )
    metadata_backup = BACKUP_DIR / (
        f"model_metadata_{timestamp}.json"
    )

    # Keep recoverable copies before changing production.
    shutil.copy2(PRODUCTION_FILE, model_backup)
    shutil.copy2(PRODUCTION_METADATA_FILE, metadata_backup)

    try:
        temporary_model = PRODUCTION_FILE.with_suffix(".joblib.tmp")
        shutil.copy2(CANDIDATE_FILE, temporary_model)
        os.replace(temporary_model, PRODUCTION_FILE)

        new_metadata = dict(candidate_metadata)
        new_metadata["status"] = "PRODUCTION"
        new_metadata["promoted_at"] = (
            datetime.now(timezone.utc).isoformat()
        )
        new_metadata["previous_model_version"] = (
            production_metadata.get("model_version")
            or production_metadata.get("version")
            or "unknown"
        )
        new_metadata["backup_model"] = str(
            model_backup.relative_to(ROOT)
        )
        new_metadata["backup_metadata"] = str(
            metadata_backup.relative_to(ROOT)
        )

        atomic_write_json(
            PRODUCTION_METADATA_FILE,
            new_metadata
        )

    except Exception:
        logger.exception(
            "Promotion failed. Restoring previous production files."
        )

        if model_backup.exists():
            shutil.copy2(model_backup, PRODUCTION_FILE)

        if metadata_backup.exists():
            shutil.copy2(metadata_backup, PRODUCTION_METADATA_FILE)

        raise

    report["promotion"] = {
        "status": "PROMOTED",
        "promoted_at": datetime.now(timezone.utc).isoformat(),
        "backup_model": str(model_backup.relative_to(ROOT)),
        "backup_metadata": str(metadata_backup.relative_to(ROOT))
    }

    atomic_write_json(REPORT_FILE, report)

    logger.info("Candidate successfully promoted.")
    logger.info("Production model: %s", PRODUCTION_FILE)
    logger.info("Backup model: %s", model_backup)
    logger.info(
        "Restart the API container to load the new model."
    )


if __name__ == "__main__":
    main()
