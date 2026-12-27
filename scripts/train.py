"""Reproduce the training workflow from the original coursework notebook.

Dataset: UCI Default of Credit Card Clients.
Algorithm: imbalanced-learn Pipeline + RandomOverSampler + RandomForestClassifier.
Split/CV/search settings intentionally mirror the supplied notebook.
"""
from pathlib import Path
import json
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_validate, RandomizedSearchCV
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
)
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler

ROOT = Path(__file__).resolve().parents[1]
RANDOM_STATE = 42
TARGET_HINT = "default"
RAW_XLS = ROOT / "data" / "raw" / "default of credit card clients.xls"
ARTIFACT_DIR = ROOT / "artifacts"
PROCESSED_DIR = ROOT / "data" / "processed"


def main():
    if not RAW_XLS.exists():
        raise FileNotFoundError(
            f"{RAW_XLS} not found. Run: python scripts/download_data.py"
        )

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Same source and header handling as the original notebook.
    raw = pd.read_excel(RAW_XLS, header=1)
    df = raw.copy().drop_duplicates()
    df.columns = [str(column).strip() for column in df.columns]
    target_col = [column for column in df.columns if TARGET_HINT in column.lower()][0]

    id_candidates = [
        column for column in df.columns
        if str(column).strip().lower() in ("id", "unnamed: 0")
    ]
    if id_candidates:
        df = df.drop(columns=[id_candidates[0]])

    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df = df.dropna(subset=[target_col])
    df[target_col] = df[target_col].astype(int)

    categorical_cols = [c for c in ["SEX", "EDUCATION", "MARRIAGE"] if c in df.columns]
    if "EDUCATION" in df.columns:
        df.loc[~df["EDUCATION"].isin([1, 2, 3, 4, 5, 6]), "EDUCATION"] = np.nan
    if "MARRIAGE" in df.columns:
        df.loc[~df["MARRIAGE"].isin([1, 2, 3]), "MARRIAGE"] = np.nan

    X = df.drop(columns=[target_col])
    y = df[target_col]
    categorical_cols = [c for c in categorical_cols if c in X.columns]
    numeric_cols = [c for c in X.columns if c not in categorical_cols]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_cols),
        ("cat", categorical_transformer, categorical_cols),
    ], remainder="drop")

    # Reproduce the notebook's initial three-model comparison.
    comparison_models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight=None, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, min_samples_leaf=2, n_jobs=-1,
            random_state=RANDOM_STATE
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.08, random_state=RANDOM_STATE
        ),
    }
    scoring = {
        "roc_auc": "roc_auc", "f1": "f1",
        "precision": "precision", "recall": "recall",
    }
    comparison_rows = []
    for model_name, estimator in comparison_models.items():
        candidate = ImbPipeline(steps=[
            ("preprocess", preprocessor),
            ("oversample", RandomOverSampler(random_state=RANDOM_STATE)),
            ("model", estimator),
        ])
        scores = cross_validate(
            candidate, X_train, y_train, cv=cv, scoring=scoring,
            n_jobs=-1, return_train_score=False,
        )
        comparison_rows.append({
            "Модель": model_name,
            "ROC-AUC mean": float(scores["test_roc_auc"].mean()),
            "ROC-AUC std": float(scores["test_roc_auc"].std()),
            "F1 mean": float(scores["test_f1"].mean()),
            "Precision mean": float(scores["test_precision"].mean()),
            "Recall mean": float(scores["test_recall"].mean()),
        })
    comparison_df = pd.DataFrame(comparison_rows).sort_values(
        "ROC-AUC mean", ascending=False
    )
    comparison_df.to_csv(ARTIFACT_DIR / "cv_model_comparison.csv", index=False)

    rf_pipeline = ImbPipeline(steps=[
        ("preprocess", preprocessor),
        ("oversample", RandomOverSampler(random_state=RANDOM_STATE)),
        ("model", RandomForestClassifier(
            n_estimators=250, min_samples_leaf=2, n_jobs=-1,
            random_state=RANDOM_STATE
        )),
    ])

    # Keep the same hyperparameter search space, CV and 12 iterations as notebook.
    param_distributions = {
        "model__n_estimators": [200, 300, 500],
        "model__max_depth": [None, 8, 12, 18],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": ["sqrt", 0.7],
    }
    search = RandomizedSearchCV(
        estimator=rf_pipeline,
        param_distributions=param_distributions,
        n_iter=12,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    test_probability = best_model.predict_proba(X_test)[:, 1]
    test_prediction = (test_probability >= 0.5).astype(int)
    test_metrics = {
        "roc_auc": float(roc_auc_score(y_test, test_probability)),
        "accuracy": float(accuracy_score(y_test, test_prediction)),
        "precision": float(precision_score(y_test, test_prediction, zero_division=0)),
        "recall": float(recall_score(y_test, test_prediction, zero_division=0)),
        "f1": float(f1_score(y_test, test_prediction, zero_division=0)),
    }

    joblib.dump(best_model, ARTIFACT_DIR / "credit_default_model.joblib")
    fitted_preprocessor = best_model.named_steps["preprocess"]
    feature_names = fitted_preprocessor.get_feature_names_out()
    importances = best_model.named_steps["model"].feature_importances_
    importance_df = pd.DataFrame({
        "Признак": feature_names, "Важность": importances
    }).sort_values("Важность", ascending=False)
    importance_df.to_csv(ARTIFACT_DIR / "feature_importance.csv", index=False)
    # Reference distribution uses the original training partition only.
    X_train.to_csv(ARTIFACT_DIR / "reference_data.csv", index=False)
    test_output = X_test.copy()
    test_output[target_col] = y_test.values
    test_output.to_csv(PROCESSED_DIR / "test_data.csv", index=False)

    metadata = {
        "project": "Credit Default Prediction",
        "dataset": "UCI Default of Credit Card Clients",
        "model": "RandomForestClassifier",
        "target": target_col,
        "n_samples": int(len(df)),
        "n_features": int(X.shape[1]),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "cv_roc_auc": float(search.best_score_),
        "best_params": search.best_params_,
        "test_metrics": test_metrics,
        "random_state": RANDOM_STATE,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    (ARTIFACT_DIR / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\nBest parameters:", search.best_params_)
    print("CV ROC-AUC:", round(search.best_score_, 4))
    print("Test metrics:", json.dumps(test_metrics, indent=2))
    print("Model and datasets saved to artifacts/ and data/processed/.")


if __name__ == "__main__":
    main()
