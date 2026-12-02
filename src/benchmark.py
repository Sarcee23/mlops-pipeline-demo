from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from .config import (
    ARTIFACT_DIR,
    FORECAST_HORIZON_DAYS,
    HOLDOUT_PREDICTIONS_PATH,
    METRICS_PATH,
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
    fit_tweedie_model,
    forecast_block,
    initialize_history,
)
from .train import _validation_windows


def _score(actual: pd.Series, predicted: pd.Series) -> dict[str, float | None]:
    errors = predicted.to_numpy(dtype=float) - actual.to_numpy(dtype=float)
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "wape": weighted_absolute_percentage_error(
            actual,
            predicted.to_numpy(dtype=float),
        ),
        "mean_bias": float(errors.mean()),
        "p90_absolute_error": float(np.quantile(np.abs(errors), 0.90)),
    }


def benchmark_tweedie() -> dict[str, object]:
    if not HOLDOUT_PREDICTIONS_PATH.is_file() or not METRICS_PATH.is_file():
        raise FileNotFoundError(
            "Current out-of-fold artifacts are required; run `python -m src.train` first"
        )

    current_metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    if current_metrics.get("forecast_horizon_days") != FORECAST_HORIZON_DAYS:
        raise ValueError("Current artifacts use a different forecast horizon")
    if current_metrics.get("training_window_days") != TRAINING_WINDOW_DAYS:
        raise ValueError("Current artifacts use a different training window")

    frame = build_silver().sort_values(
        ["date", "store_nbr", "family"]
    ).reset_index(drop=True)
    dates = np.sort(frame["date"].drop_duplicates().to_numpy())
    windows = _validation_windows(dates)
    if len(current_metrics.get("validation_folds", [])) != len(windows):
        raise ValueError("Current artifacts use different rolling validation folds")
    history_features = add_history_features(frame)
    current = pd.read_csv(HOLDOUT_PREDICTIONS_PATH, parse_dates=["date"])
    current = current[
        [
            "date",
            "store_nbr",
            "family",
            "validation_fold",
            "actual_sales",
            "predicted_sales",
        ]
    ].rename(columns={"predicted_sales": "current_prediction"})
    benchmark_folds: list[pd.DataFrame] = []
    fold_metrics: list[dict[str, object]] = []

    for fold_number, (validation_start, validation_end) in enumerate(windows, start=1):
        training_rows = history_features.loc[
            (history_features["date"] < validation_start)
            & (history_features["date"] >= validation_start - pd.Timedelta(
                days=TRAINING_WINDOW_DAYS
            ))
            & history_features["seasonal_baseline"].notna()
        ]
        if training_rows.empty:
            raise ValueError(f"No training rows precede {validation_start.date()}")

        validation_rows = frame.loc[
            frame["date"].between(validation_start, validation_end)
        ].copy()
        origin = validation_start - pd.Timedelta(days=1)
        history = initialize_history(frame, origin)
        candidate_model = fit_tweedie_model(training_rows)
        candidate_forecast = forecast_block(
            candidate_model,
            validation_rows,
            clone_history(history),
            prediction_mode="direct",
        )
        baseline_forecast = forecast_block(
            None,
            validation_rows,
            clone_history(history),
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
        benchmark_folds.append(predictions)

        reference = current.loc[current["validation_fold"] == fold_number]
        aligned = predictions.merge(
            reference[
                ["date", "store_nbr", "family", "current_prediction"]
            ],
            on=["date", "store_nbr", "family"],
            how="left",
            validate="one_to_one",
        )
        if aligned["current_prediction"].isna().any():
            raise ValueError(f"Current predictions do not align for fold {fold_number}")
        candidate_score = _score(
            aligned["actual_sales"],
            aligned["predicted_sales"],
        )
        current_score = _score(
            aligned["actual_sales"],
            aligned["current_prediction"],
        )
        fold_metrics.append({
            "fold": fold_number,
            "validation_start": validation_start.date().isoformat(),
            "validation_end": validation_end.date().isoformat(),
            "current_model": current_score,
            "tweedie": candidate_score,
        })
        print(
            f"Fold {fold_number}/{len(windows)} "
            f"({validation_start.date()} to {validation_end.date()}): "
            f"current WAPE={current_score['wape']:.4f}, "
            f"Tweedie WAPE={candidate_score['wape']:.4f}"
        )

    predictions = pd.concat(benchmark_folds, ignore_index=True)
    aligned = predictions.merge(
        current,
        on=["date", "store_nbr", "family", "validation_fold", "actual_sales"],
        how="left",
        validate="one_to_one",
    )
    if aligned["current_prediction"].isna().any():
        raise ValueError("Current and Tweedie out-of-fold predictions do not align")

    current_score = _score(aligned["actual_sales"], aligned["current_prediction"])
    tweedie_score = _score(aligned["actual_sales"], aligned["predicted_sales"])
    result: dict[str, object] = {
        "candidate": "LightGBM Tweedie direct demand",
        "objective": "tweedie",
        "tweedie_variance_power": 1.5,
        "forecast_horizon_days": FORECAST_HORIZON_DAYS,
        "training_window_days": TRAINING_WINDOW_DAYS,
        "validation_folds": fold_metrics,
        "current_model": current_score,
        "tweedie": tweedie_score,
        "relative_wape_reduction": (
            (current_score["wape"] - tweedie_score["wape"])
            / current_score["wape"]
            if current_score["wape"] and tweedie_score["wape"] is not None
            else None
        ),
        "family_metrics": summarize_forecast_groups(
            predictions,
            ["family"],
        ).to_dict(orient="records"),
        "demand_density_metrics": summarize_forecast_groups(
            predictions,
            ["demand_density_segment"],
        ).to_dict(orient="records"),
    }
    output_path = ARTIFACT_DIR / "tweedie_benchmark.json"
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "current_model": current_score,
        "tweedie": tweedie_score,
        "relative_wape_reduction": result["relative_wape_reduction"],
        "results_path": str(output_path),
    }, indent=2))
    return result


if __name__ == "__main__":
    benchmark_tweedie()
