"""Download the original UCI Default of Credit Card Clients dataset."""
from pathlib import Path
import zipfile
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
ZIP_PATH = RAW_DIR / "credit_default_uci.zip"
XLS_PATH = RAW_DIR / "default of credit card clients.xls"
URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"

if not XLS_PATH.exists():
    print(f"Downloading dataset from UCI: {URL}")
    response = requests.get(URL, timeout=120)
    response.raise_for_status()
    ZIP_PATH.write_bytes(response.content)
    with zipfile.ZipFile(ZIP_PATH) as archive:
        candidates = [name for name in archive.namelist() if name.lower().endswith(".xls")]
        if not candidates:
            raise FileNotFoundError("The UCI archive does not contain an XLS file.")
        extracted = archive.extract(candidates[0], RAW_DIR)
        Path(extracted).replace(XLS_PATH)

print(f"Dataset ready: {XLS_PATH}")
