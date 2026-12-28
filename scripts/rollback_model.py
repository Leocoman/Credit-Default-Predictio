
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import logging
import os
import shutil


ROOT = Path(__file__).resolve().parents[1]

PRODUCTION_FILE = ROOT / "artifacts" / "credit_default_model.joblib"
PRODUCTION_METADATA_FILE = ROOT / "artifacts" / "model_metadata.json"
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
        description="Restore a previous production model."
    )
    parser.add_argument(
        "--model-backup",
        required=True,
        help="Path to the model backup file."
    )
    parser.add_argument(
        "--metadata-backup",
        required=True,
        help="Path to the metadata backup file."
    )
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="Confirm production rollback."
    )

    args = parser.parse_args()

    if not args.confirm:
        raise SystemExit(
            "Rollback blocked. Add --confirm to proceed."
        )

    model_backup = (ROOT / args.model_backup).resolve()
    metadata_backup = (ROOT / args.metadata_backup).resolve()

    # Backups must remain inside the project backup directory.
    try:
        model_backup.relative_to(BACKUP_DIR.resolve())
        metadata_backup.relative_to(BACKUP_DIR.resolve())
    except ValueError:
        raise ValueError(
            "Backup files must be located inside artifacts/backups."
        )

    if not model_backup.is_file():
        raise FileNotFoundError(model_backup)

    if not metadata_backup.is_file():
        raise FileNotFoundError(metadata_backup)

    restored_metadata = load_json(metadata_backup)
    current_metadata = load_json(PRODUCTION_METADATA_FILE)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    # Preserve the current production version before rollback.
    current_model_backup = BACKUP_DIR / (
        f"model_before_rollback_{timestamp}.joblib"
    )
    current_metadata_backup = BACKUP_DIR / (
        f"metadata_before_rollback_{timestamp}.json"
    )

    shutil.copy2(PRODUCTION_FILE, current_model_backup)
    shutil.copy2(
        PRODUCTION_METADATA_FILE,
        current_metadata_backup
    )

    try:
        temporary_model = PRODUCTION_FILE.with_suffix(".joblib.tmp")
        shutil.copy2(model_backup, temporary_model)
        os.replace(temporary_model, PRODUCTION_FILE)

        restored_metadata["status"] = "PRODUCTION"
        restored_metadata["restored_at"] = (
            datetime.now(timezone.utc).isoformat()
        )
        restored_metadata["rollback_from_version"] = (
            current_metadata.get("model_version")
            or current_metadata.get("version")
            or "unknown"
        )

        atomic_write_json(
            PRODUCTION_METADATA_FILE,
            restored_metadata
        )

    except Exception:
        logger.exception(
            "Rollback failed. Restoring the previous current version."
        )

        shutil.copy2(current_model_backup, PRODUCTION_FILE)
        shutil.copy2(
            current_metadata_backup,
            PRODUCTION_METADATA_FILE
        )
        raise

    logger.info("Rollback completed successfully.")
    logger.info("Restored model: %s", model_backup)
    logger.info("Production metadata: %s", PRODUCTION_METADATA_FILE)
    logger.info("Previous production backup: %s", current_model_backup)


if __name__ == "__main__":
    main()
