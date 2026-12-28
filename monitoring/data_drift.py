
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

REFERENCE_PATH = ROOT / "artifacts" / "reference_data.csv"
PREDICTION_LOG = ROOT / "logs" / "predictions.jsonl"

REPORT_DIR = ROOT / "reports"
JSON_REPORT = REPORT_DIR / "data_drift_latest.json"
CSV_REPORT = REPORT_DIR / "data_drift_features.csv"

PSI_WARNING = 0.10
PSI_DRIFT = 0.20

MINIMUM_ROWS = 30
MAX_LOG_ROWS = 500


def load_reference():
    if not REFERENCE_PATH.exists():
        raise FileNotFoundError(
            f"Reference data not found: {REFERENCE_PATH}"
        )

    reference = pd.read_csv(REFERENCE_PATH)

    if reference.empty:
        raise ValueError("Reference data is empty.")

    return reference


def load_current_data(window=MAX_LOG_ROWS):
    if not PREDICTION_LOG.exists():
        raise FileNotFoundError(
            f"Prediction log not found: {PREDICTION_LOG}"
        )

    records = []

    with PREDICTION_LOG.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            try:
                record = json.loads(line)

                if isinstance(record.get("features"), dict):
                    records.append(record["features"])

            except json.JSONDecodeError:
                continue

    if not records:
        raise ValueError("No valid prediction records found.")

    current = pd.DataFrame(records)

    return current.tail(window).reset_index(drop=True)


def calculate_psi(reference, current, bins=10):
    """
    Calculate Population Stability Index.

    Categorical/discrete features:
        Compare frequency of each category.

    Continuous features:
        Use quantile bins calculated from reference data.
    """

    reference = pd.Series(reference).dropna()
    current = pd.Series(current).dropna()

    if len(reference) == 0 or len(current) == 0:
        return None

    is_discrete = (
        reference.nunique() <= 20
        and np.all(np.isclose(
            pd.to_numeric(reference, errors="coerce").dropna(),
            np.round(
                pd.to_numeric(reference, errors="coerce").dropna()
            )
        ))
    )

    epsilon = 1e-6

    if is_discrete:
        ref_values = reference.astype(str)
        cur_values = current.astype(str)

        categories = sorted(
            set(ref_values.unique()) |
            set(cur_values.unique())
        )

        ref_counts = (
            ref_values.value_counts(normalize=True)
            .reindex(categories, fill_value=0)
            .values
        )

        cur_counts = (
            cur_values.value_counts(normalize=True)
            .reindex(categories, fill_value=0)
            .values
        )

    else:
        reference_numeric = pd.to_numeric(
            reference, errors="coerce"
        ).dropna()

        current_numeric = pd.to_numeric(
            current, errors="coerce"
        ).dropna()

        quantiles = np.linspace(0, 1, bins + 1)

        edges = np.unique(
            np.quantile(reference_numeric, quantiles)
        )

        if len(edges) < 2:
            return 0.0

        edges[0] = -np.inf
        edges[-1] = np.inf

        ref_counts, _ = np.histogram(
            reference_numeric, bins=edges
        )

        cur_counts, _ = np.histogram(
            current_numeric, bins=edges
        )

        ref_counts = ref_counts.astype(float)
        cur_counts = cur_counts.astype(float)

        ref_counts /= ref_counts.sum()
        cur_counts /= cur_counts.sum()

    ref_counts = np.clip(ref_counts, epsilon, None)
    cur_counts = np.clip(cur_counts, epsilon, None)

    psi = np.sum(
        (cur_counts - ref_counts)
        * np.log(cur_counts / ref_counts)
    )

    return float(psi)


def analyze_drift(
    reference,
    current,
    psi_threshold=PSI_DRIFT,
    minimum_rows=MINIMUM_ROWS
):
    missing = sorted(set(reference.columns) - set(current.columns))

    if missing:
        raise ValueError(
            f"Missing features in current data: {missing}"
        )

    current = current[reference.columns]

    if len(current) < minimum_rows:
        return {
            "status": "INSUFFICIENT_DATA",
            "message": (
                f"At least {minimum_rows} prediction records "
                "are required."
            ),
            "reference_rows": int(len(reference)),
            "current_rows": int(len(current)),
            "drift_share": None,
            "drifted_features": [],
            "features": []
        }

    results = []

    for feature in reference.columns:
        psi = calculate_psi(
            reference[feature],
            current[feature]
        )

        if psi is None:
            status = "NOT_AVAILABLE"
        elif psi >= psi_threshold:
            status = "DRIFT"
        elif psi >= PSI_WARNING:
            status = "WARNING"
        else:
            status = "STABLE"

        results.append({
            "feature": feature,
            "psi": psi,
            "status": status
        })

    result_df = pd.DataFrame(results)

    drifted = result_df[
        result_df["status"] == "DRIFT"
    ]["feature"].tolist()

    warning = result_df[
        result_df["status"] == "WARNING"
    ]["feature"].tolist()

    drift_share = len(drifted) / len(reference.columns)

    if drift_share >= 0.20:
        global_status = "DRIFT_DETECTED"
    elif drifted or warning:
        global_status = "WARNING"
    else:
        global_status = "STABLE"

    return {
        "status": global_status,
        "reference_rows": int(len(reference)),
        "current_rows": int(len(current)),
        "total_features": int(len(reference.columns)),
        "drifted_features_count": len(drifted),
        "drift_share": float(drift_share),
        "drifted_features": drifted,
        "warning_features": warning,
        "psi_threshold": psi_threshold,
        "features": results
    }


def save_report(report):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report["generated_at"] = datetime.now(
        timezone.utc
    ).isoformat()

    JSON_REPORT.write_text(
        json.dumps(report, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    if report.get("features"):
        pd.DataFrame(report["features"]).to_csv(
            CSV_REPORT,
            index=False
        )

    print(f"JSON report: {JSON_REPORT}")
    print(f"CSV report:  {CSV_REPORT}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--window",
        type=int,
        default=MAX_LOG_ROWS
    )

    parser.add_argument(
        "--min-rows",
        type=int,
        default=MINIMUM_ROWS
    )

    args = parser.parse_args()

    reference = load_reference()

    current = load_current_data(
        window=args.window
    )

    report = analyze_drift(
        reference,
        current,
        minimum_rows=args.min_rows
    )

    save_report(report)

    print("\nDATA DRIFT RESULT")
    print("=================")
    print("Status:", report["status"])
    print("Reference rows:", report["reference_rows"])
    print("Current rows:", report["current_rows"])

    if report.get("drift_share") is not None:
        print(
            "Drifted feature percentage:",
            f"{report['drift_share'] * 100:.2f}%"
        )

    print("Drifted features:", report.get("drifted_features", []))


if __name__ == "__main__":
    main()
