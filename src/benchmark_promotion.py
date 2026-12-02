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
    SILVER_TRAIN_PATH,
    TRAINING_WINDOW_DAYS,
)
from .evaluation import (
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


def _summary_by_group(
    frame: pd.DataFrame,
    prediction_column: str,
    group_column: str,
) -> list[dict[str, object]]:
    grouped = frame.copy()
    grouped["predicted_sales"] = grouped[prediction_column]
    return summarize_forecast_groups(
        grouped,
        [group_column],
    ).to_dict(orient="records")


def benchmark_promotion_reweighting() -> dict[str, object]:
    for path in (HOLDOUT_PREDICTIONS_PATH, METRICS_PATH, SILVER_TRAIN_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    if metrics.get("forecast_horizon_days") != FORECAST_HORIZON_DAYS:
        raise ValueError("Current artifacts use a different forecast horizon")
    if metrics.get("training_window_days") != TRAINING_WINDOW_DAYS:
        raise ValueError("Current artifacts use a different training window")
    predictions = pd.read_csv(HOLDOUT_PREDICTIONS_PATH, parse_dates=["date"])
    frame = pd.read_csv(
        SILVER_TRAIN_PATH,
        usecols=[
            "date",
            "store_nbr",
            "family",
            "sales",
            "onpromotion",
            "is_holiday",
            "is_payday",
            "year",
            "month",
            "day",
            "dayofweek",
            "is_weekend",
            "dayofyear_sin",
            "dayofyear_cos",
            "city",
            "state",
            "type",
            "cluster",
        ],
        parse_dates=["date"],
    ).sort_values(["date", "store_nbr", "family"]).reset_index(drop=True)
    dates = np.sort(frame["date"].drop_duplicates().to_numpy())
    windows = _validation_windows(dates)
    if len(metrics.get("validation_folds", [])) != len(windows):
        raise ValueError("Current artifacts use different rolling validation folds")

    feature_frame = add_history_features(frame)
    fold_predictions: list[pd.DataFrame] = []
    fold_metrics: list[dict[str, object]] = []
    promotion_regimes: list[dict[str, object]] = []
    for fold_number, (validation_start, validation_end) in enumerate(windows, start=1):
        training_rows = feature_frame.loc[
            (feature_frame["date"] < validation_start)
            & (feature_frame["date"] >= validation_start - pd.Timedelta(
                days=TRAINING_WINDOW_DAYS
            ))
            & feature_frame["seasonal_baseline"].notna()
        ]
        validation_rows = frame.loc[
            frame["date"].between(validation_start, validation_end)
        ].copy()
        target_promotion_share = float(
            (validation_rows["onpromotion"] > 0).mean()
        )
        training_promotion_share = float(
            (training_rows["onpromotion"] > 0).mean()
        )
        model = fit_residual_model(
            training_rows,
            target_promotion_share=target_promotion_share,
        )
        origin = validation_start - pd.Timedelta(days=1)
        history = initialize_history(frame, origin)
        forecast = forecast_block(
            model,
            validation_rows,
            clone_history(history),
        )
        baseline = forecast_block(
            None,
            validation_rows,
            clone_history(history),
        )
        candidate = build_holdout_predictions(
            validation_rows,
            forecast["predicted_sales"].to_numpy(),
            baseline["predicted_sales"].to_numpy(),
        )
        candidate["validation_fold"] = fold_number
        fold_predictions.append(candidate)

        current_fold = predictions.loc[
            predictions["validation_fold"] == fold_number,
            ["date", "store_nbr", "family", "predicted_sales"],
        ].rename(columns={"predicted_sales": "current_prediction"})
        aligned = candidate.merge(
            current_fold,
            on=["date", "store_nbr", "family"],
            how="left",
            validate="one_to_one",
        )
        if aligned["current_prediction"].isna().any():
            raise ValueError(f"Current predictions do not align for fold {fold_number}")
        fold_metrics.append({
            "fold": fold_number,
            "validation_start": validation_start.date().isoformat(),
            "validation_end": validation_end.date().isoformat(),
            "training_promotion_row_share": training_promotion_share,
            "validation_promotion_row_share": target_promotion_share,
            "current": _score(
                aligned["actual_sales"],
                aligned["current_prediction"],
            ),
            "reweighted": _score(
                aligned["actual_sales"],
                aligned["predicted_sales"],
            ),
        })
        promotion_regimes.append({
            "fold": fold_number,
            "validation_start": validation_start.date().isoformat(),
            "training_promotion_row_share": training_promotion_share,
            "validation_promotion_row_share": target_promotion_share,
            "promotion_share_change": target_promotion_share - training_promotion_share,
        })
        print(
            f"Fold {fold_number}/{len(windows)}: "
            f"current WAPE={fold_metrics[-1]['current']['wape']:.4f}, "
            f"promotion-reweighted WAPE={fold_metrics[-1]['reweighted']['wape']:.4f}"
        )

    candidate_predictions = pd.concat(fold_predictions, ignore_index=True)
    current_predictions = predictions[
        ["date", "store_nbr", "family", "validation_fold", "actual_sales", "predicted_sales"]
    ].rename(columns={"predicted_sales": "current_prediction"})
    aligned = candidate_predictions.merge(
        current_predictions,
        on=["date", "store_nbr", "family", "validation_fold", "actual_sales"],
        how="left",
        validate="one_to_one",
    )
    if aligned["current_prediction"].isna().any():
        raise ValueError("Current and reweighted forecasts do not align")

    promotion_view = aligned.assign(
        promotion_status=np.where(
            aligned["onpromotion"] > 0,
            "promotion",
            "no_promotion",
        )
    )
    current_score = _score(
        aligned["actual_sales"],
        aligned["current_prediction"],
    )
    reweighted_score = _score(
        aligned["actual_sales"],
        aligned["predicted_sales"],
    )
    result: dict[str, object] = {
        "candidate": "LightGBM residual model reweighted to known horizon promotion share",
        "target_promotion_share_source": "known onpromotion values in each forecast horizon",
        "forecast_horizon_days": FORECAST_HORIZON_DAYS,
        "training_window_days": TRAINING_WINDOW_DAYS,
        "folds": fold_metrics,
        "promotion_regimes": promotion_regimes,
        "current": current_score,
        "reweighted": reweighted_score,
        "promotion_share_relative_wape_reduction": (
            (current_score["wape"] - reweighted_score["wape"])
            / current_score["wape"]
            if current_score["wape"] and reweighted_score["wape"] is not None
            else None
        ),
        "current_by_promotion": _summary_by_group(
            promotion_view,
            "current_prediction",
            "promotion_status",
        ),
        "reweighted_by_promotion": _summary_by_group(
            promotion_view,
            "predicted_sales",
            "promotion_status",
        ),
    }
    output_path = ARTIFACT_DIR / "promotion_reweighting_benchmark.json"
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "current": result["current"],
        "reweighted": result["reweighted"],
        "promotion_regimes": promotion_regimes,
        "results_path": str(output_path),
    }, indent=2))
    return result


if __name__ == "__main__":
    benchmark_promotion_reweighting()
