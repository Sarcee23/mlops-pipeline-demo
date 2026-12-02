from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .config import (
    ARTIFACT_DIR,
    FEATURE_NAMES,
    FORECAST_HORIZON_DAYS,
    HOLDOUT_PREDICTIONS_PATH,
    METRICS_PATH,
    MODEL_PATH,
    MODEL_VERSION,
    RANDOM_STATE,
    ROLLING_FOLD_SPACING_DAYS,
    ROLLING_VALIDATION_FOLDS,
    TARGET_NAME,
    TRAINING_WINDOW_DAYS,
)
from .data_pipeline import build_silver
from .evaluation import (
    add_demand_density_segment,
    build_holdout_predictions,
    summarize_forecast_groups,
    weighted_absolute_percentage_error,
)
from .time_series import (
    add_history_features,
    clone_history,
    fit_residual_model,
    forecast_block,
    initialize_history,
)


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent.parent,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validation_windows(dates: np.ndarray) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    windows: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    latest_date = pd.Timestamp(dates[-1])
    earliest_date = pd.Timestamp(dates[0])
    available_dates = pd.DatetimeIndex(dates)
    for fold in range(ROLLING_VALIDATION_FOLDS):
        validation_end = latest_date - pd.Timedelta(
            days=fold * ROLLING_FOLD_SPACING_DAYS
        )
        validation_start = validation_end - pd.Timedelta(
            days=FORECAST_HORIZON_DAYS - 1
        )
        if validation_start <= earliest_date:
            break
        expected_dates = pd.date_range(
            validation_start,
            validation_end,
            freq="D",
        )
        if not expected_dates.isin(available_dates).all():
            raise ValueError(
                f"Validation window {validation_start.date()} to "
                f"{validation_end.date()} has missing calendar dates"
            )
        windows.append((validation_start, validation_end))
    return list(reversed(windows))


def _score_predictions(predictions: pd.DataFrame) -> dict[str, float | None]:
    actual = predictions["actual_sales"]
    predicted = predictions["predicted_sales"].to_numpy()
    baseline = predictions["baseline_prediction"].to_numpy()
    return {
        "candidate_mae": float(mean_absolute_error(actual, predicted)),
        "baseline_mae": float(mean_absolute_error(actual, baseline)),
        "candidate_wape": weighted_absolute_percentage_error(actual, predicted),
        "baseline_wape": weighted_absolute_percentage_error(actual, baseline),
        "candidate_rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "candidate_r2": float(r2_score(actual, predicted)),
        "candidate_mean_bias": float(np.mean(predicted - actual.to_numpy())),
    }


def train() -> dict[str, object]:
    frame = build_silver().sort_values(
        ["date", "store_nbr", "family"]
    ).reset_index(drop=True)
    dates = np.sort(frame["date"].drop_duplicates().to_numpy())
    windows = _validation_windows(dates)
    if len(windows) < 3:
        raise ValueError("Not enough dates to create three rolling validation windows")

    model_frame = add_history_features(frame)
    fold_predictions: list[pd.DataFrame] = []
    fold_metrics: list[dict[str, object]] = []

    for fold_number, (validation_start, validation_end) in enumerate(windows, start=1):
        training_rows = model_frame.loc[
            (model_frame["date"] < validation_start)
            & (model_frame["date"] >= validation_start - pd.Timedelta(
                days=TRAINING_WINDOW_DAYS
            ))
            & model_frame["seasonal_baseline"].notna()
        ]
        if training_rows.empty:
            raise ValueError(f"No training rows precede {validation_start.date()}")

        model = fit_residual_model(training_rows)
        validation_rows = frame.loc[
            frame["date"].between(validation_start, validation_end)
        ].copy()
        origin = validation_start - pd.Timedelta(days=1)
        promotion_training_rows = frame.loc[
            frame["date"].between(
                validation_start - pd.Timedelta(days=TRAINING_WINDOW_DAYS),
                origin,
            )
        ]
        initial_history = initialize_history(frame, origin)

        candidate_forecast = forecast_block(
            model,
            validation_rows,
            clone_history(initial_history),
        )
        baseline_forecast = forecast_block(
            None,
            validation_rows,
            clone_history(initial_history),
        )
        predictions = build_holdout_predictions(
            validation_rows,
            candidate_forecast["predicted_sales"].to_numpy(),
            baseline_forecast["predicted_sales"].to_numpy(),
        )
        predictions = add_demand_density_segment(
            predictions,
            frame,
            origin,
            TRAINING_WINDOW_DAYS,
        )
        predictions["validation_fold"] = fold_number
        fold_predictions.append(predictions)
        fold_metrics.append({
            "fold": fold_number,
            "train_date_max": origin.date().isoformat(),
            "validation_start": validation_start.date().isoformat(),
            "validation_end": validation_end.date().isoformat(),
            "training_promotion_row_share": float(
                (promotion_training_rows["onpromotion"] > 0).mean()
            ),
            "validation_promotion_row_share": float(
                (validation_rows["onpromotion"] > 0).mean()
            ),
            **_score_predictions(predictions),
        })
        print(
            f"Fold {fold_number}/{len(windows)} "
            f"({validation_start.date()} to {validation_end.date()}): "
            f"model MAE={fold_metrics[-1]['candidate_mae']:.2f}, "
            f"seasonal MAE={fold_metrics[-1]['baseline_mae']:.2f}"
        )

    out_of_fold = pd.concat(fold_predictions, ignore_index=True)
    aggregate = _score_predictions(out_of_fold)
    family_metrics = summarize_forecast_groups(
        out_of_fold,
        ["family"],
    ).to_dict(orient="records")
    demand_density_metrics = summarize_forecast_groups(
        out_of_fold,
        ["demand_density_segment"],
    ).to_dict(orient="records")
    promotion_metrics = summarize_forecast_groups(
        out_of_fold.assign(
            promotion_status=np.where(
                out_of_fold["onpromotion"] > 0,
                "promotion",
                "no_promotion",
            )
        ),
        ["promotion_status"],
    ).to_dict(orient="records")
    if aggregate["candidate_mae"] is None or aggregate["baseline_mae"] is None:
        raise RuntimeError("Rolling validation did not produce MAE scores")
    if aggregate["candidate_mae"] >= aggregate["baseline_mae"]:
        raise RuntimeError(
            "Model quality gate failed: rolling-origin LightGBM MAE "
            f"{aggregate['candidate_mae']:.6f} is not below seasonal baseline MAE "
            f"{aggregate['baseline_mae']:.6f}; artifacts were not replaced"
        )

    final_cutoff = frame["date"].max() - pd.Timedelta(days=TRAINING_WINDOW_DAYS)
    final_training_rows = model_frame.loc[
        (model_frame["date"] >= final_cutoff)
        & model_frame["seasonal_baseline"].notna()
    ]
    final_model = fit_residual_model(final_training_rows)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, MODEL_PATH)
    out_of_fold.to_csv(
        HOLDOUT_PREDICTIONS_PATH,
        index=False,
        compression="gzip",
    )

    out_of_fold["underforecast_error"] = (
        out_of_fold["actual_sales"] - out_of_fold["predicted_sales"]
    )
    series_buffers = (
        out_of_fold.groupby(["store_nbr", "family"], observed=True)["underforecast_error"]
        .quantile(0.90)
        .clip(lower=0)
    )
    inventory_buffer_by_series = {
        f"{int(store_nbr)}|{family}": float(buffer)
        for (store_nbr, family), buffer in series_buffers.items()
    }
    residuals = out_of_fold["actual_sales"] - out_of_fold["predicted_sales"]

    metrics: dict[str, object] = {
        **aggregate,
        "holdout_residual_std": float(residuals.std(ddof=0)),
        "underforecast_p90": float(residuals.quantile(0.90)),
        "inventory_buffer_by_series": inventory_buffer_by_series,
        "family_metrics": family_metrics,
        "demand_density_metrics": demand_density_metrics,
        "promotion_metrics": promotion_metrics,
        "validation_folds": fold_metrics,
        "validation_method": (
            f"{len(windows)} rolling-origin folds, {FORECAST_HORIZON_DAYS} days "
            f"per fold, trailing {TRAINING_WINDOW_DAYS}-day training window"
        ),
        "forecast_horizon_days": FORECAST_HORIZON_DAYS,
        "training_window_days": TRAINING_WINDOW_DAYS,
        "train_date_min": pd.Timestamp(frame["date"].min()).isoformat(),
        "train_date_max": pd.Timestamp(frame["date"].max()).isoformat(),
        "test_date_min": out_of_fold["date"].min().isoformat(),
        "test_date_max": out_of_fold["date"].max().isoformat(),
        "feature_names": FEATURE_NAMES,
        "target_name": TARGET_NAME,
        "baseline_name": "recursive same-weekday median of prior four weeks",
        "model_name": "LightGBM L1 residual correction",
        "model_version": MODEL_VERSION,
        "git_commit": _git_commit(),
        "artifact_sha256": _sha256(MODEL_PATH),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in metrics.items()
                      if key not in {"validation_folds", "inventory_buffer_by_series"}}, indent=2))
    return metrics


if __name__ == "__main__":
    train()
