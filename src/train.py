from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .config import (
    ARTIFACT_DIR,
    CATEGORICAL_FEATURES,
    FEATURE_NAMES,
    HOLDOUT_PREDICTIONS_PATH,
    METRICS_PATH,
    MODEL_PATH,
    MODEL_VERSION,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    SILVER_TRAIN_PATH,
    TARGET_NAME,
)
from .data_pipeline import build_silver
from .evaluation import build_holdout_predictions, weighted_absolute_percentage_error


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent.parent,
            stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train() -> dict[str, object]:
    df = build_silver()
    df = df.sort_values("date").reset_index(drop=True)
    unique_dates = np.sort(df["date"].drop_duplicates().to_numpy())
    split_index = int(len(unique_dates) * 0.80)
    train_dates = unique_dates[:split_index]
    test_dates = unique_dates[split_index:]
    train_df = df[df["date"].isin(train_dates)].copy()
    test_df = df[df["date"].isin(test_dates)].copy()

    assert train_df["date"].max() < test_df["date"].min()

    X_train = train_df[FEATURE_NAMES]
    y_train = train_df[TARGET_NAME]
    X_test = test_df[FEATURE_NAMES]
    y_test = test_df[TARGET_NAME]

    baseline = DummyRegressor(strategy="median")
    baseline.fit(X_train, y_train)
    baseline_pred = baseline.predict(X_test)
    baseline_mae = mean_absolute_error(y_test, baseline_pred)

    preprocessor = ColumnTransformer(
        [
            ("numeric", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
            (
                "categorical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    candidate = Pipeline([
        ("preprocessor", preprocessor),
        ("estimator", Ridge(alpha=1.0)),
    ])
    candidate.fit(X_train, y_train)
    candidate_pred = np.maximum(candidate.predict(X_test), 0.0)

    candidate_mae = mean_absolute_error(y_test, candidate_pred)
    candidate_rmse = float(np.sqrt(mean_squared_error(y_test, candidate_pred)))
    candidate_r2 = r2_score(y_test, candidate_pred)
    if not candidate_mae < baseline_mae:
        raise RuntimeError(
            f"Model quality gate failed: candidate MAE {candidate_mae:.6f} "
            f"must be below baseline MAE {baseline_mae:.6f}"
        )

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(candidate, MODEL_PATH)
    holdout_predictions = build_holdout_predictions(
        test_df,
        candidate_pred,
        baseline_pred,
    )
    holdout_predictions.to_csv(
        HOLDOUT_PREDICTIONS_PATH,
        index=False,
        compression="gzip",
    )

    residual_std = float(np.std(y_test.to_numpy() - candidate_pred))
    baseline_wape = weighted_absolute_percentage_error(y_test, baseline_pred)
    candidate_wape = weighted_absolute_percentage_error(y_test, candidate_pred)
    metrics: dict[str, object] = {
        "baseline_mae": float(baseline_mae),
        "candidate_mae": float(candidate_mae),
        "candidate_rmse": candidate_rmse,
        "candidate_r2": float(candidate_r2),
        "baseline_wape": baseline_wape,
        "candidate_wape": candidate_wape,
        "candidate_mean_bias": float(np.mean(candidate_pred - y_test.to_numpy())),
        "holdout_residual_std": residual_std,
        "train_date_min": pd.Timestamp(train_df["date"].min()).isoformat(),
        "train_date_max": pd.Timestamp(train_df["date"].max()).isoformat(),
        "test_date_min": pd.Timestamp(test_df["date"].min()).isoformat(),
        "test_date_max": pd.Timestamp(test_df["date"].max()).isoformat(),
        "feature_names": FEATURE_NAMES,
        "target_name": TARGET_NAME,
        "model_version": MODEL_VERSION,
        "git_commit": _git_commit(),
        "artifact_sha256": _sha256(MODEL_PATH),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    train()
