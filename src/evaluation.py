from __future__ import annotations

import numpy as np
import pandas as pd


def build_holdout_predictions(
    holdout: pd.DataFrame,
    candidate_predictions: np.ndarray,
    baseline_predictions: np.ndarray,
) -> pd.DataFrame:
    required = {
        "date",
        "store_nbr",
        "family",
        "sales",
        "onpromotion",
        "is_holiday",
        "is_payday",
    }
    missing = required.difference(holdout.columns)
    if missing:
        raise ValueError(f"Holdout data missing required columns: {sorted(missing)}")
    if len(holdout) != len(candidate_predictions) or len(holdout) != len(baseline_predictions):
        raise ValueError("Prediction arrays must match the holdout row count")

    result = holdout[
        ["date", "store_nbr", "family", "sales", "onpromotion", "is_holiday", "is_payday"]
    ].copy()
    result = result.rename(columns={"sales": "actual_sales"})
    result["predicted_sales"] = np.maximum(candidate_predictions, 0.0)
    result["baseline_prediction"] = baseline_predictions
    result["forecast_error"] = result["predicted_sales"] - result["actual_sales"]
    result["absolute_error"] = result["forecast_error"].abs()
    return result


def weighted_absolute_percentage_error(
    actual: pd.Series,
    predicted: np.ndarray,
) -> float | None:
    actual_total = float(actual.sum())
    if actual_total <= 0:
        return None
    return float(np.abs(actual.to_numpy() - predicted).sum() / actual_total)


def add_demand_density_segment(
    predictions: pd.DataFrame,
    history: pd.DataFrame,
    cutoff: pd.Timestamp,
    window_days: int,
    zero_share_threshold: float = 0.5,
) -> pd.DataFrame:
    required_history = {"date", "store_nbr", "family", "sales"}
    required_predictions = {"store_nbr", "family"}
    if required_history.difference(history.columns):
        raise ValueError("History is missing fields required for demand segmentation")
    if required_predictions.difference(predictions.columns):
        raise ValueError("Predictions are missing fields required for demand segmentation")
    if window_days <= 0:
        raise ValueError("Demand segmentation window must be positive")
    if not 0.0 <= zero_share_threshold <= 1.0:
        raise ValueError("Zero-sales threshold must be between zero and one")

    start = cutoff - pd.Timedelta(days=window_days - 1)
    training_history = history.loc[
        history["date"].between(start, cutoff),
        ["store_nbr", "family", "sales"],
    ]
    if training_history.empty:
        raise ValueError("No historical sales are available for demand segmentation")

    series_density = (
        training_history.groupby(
            ["store_nbr", "family"],
            observed=True,
            as_index=False,
        )["sales"]
        .agg(zero_sales_share=lambda values: float((values == 0).mean()))
    )
    series_density["demand_density_segment"] = np.where(
        series_density["zero_sales_share"] >= zero_share_threshold,
        "intermittent",
        "regular",
    )
    result = predictions.merge(
        series_density[["store_nbr", "family", "demand_density_segment"]],
        on=["store_nbr", "family"],
        how="left",
        validate="many_to_one",
    )
    if result["demand_density_segment"].isna().any():
        raise ValueError("Some forecast series lack cutoff-safe demand history")
    return result


def summarize_forecast_groups(
    predictions: pd.DataFrame,
    group_columns: list[str],
) -> pd.DataFrame:
    required = {
        *group_columns,
        "actual_sales",
        "predicted_sales",
    }
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Forecast metrics input missing columns: {sorted(missing)}")
    if not group_columns:
        raise ValueError("At least one grouping column is required")

    summaries: list[dict[str, object]] = []
    for key, group in predictions.groupby(
        group_columns,
        dropna=False,
        observed=True,
        sort=False,
    ):
        key_values = key if isinstance(key, tuple) else (key,)
        actual = group["actual_sales"]
        predicted = group["predicted_sales"].to_numpy(dtype=float)
        errors = predicted - actual.to_numpy(dtype=float)
        absolute_errors = np.abs(errors)
        summary: dict[str, object] = dict(zip(group_columns, key_values))
        summary.update({
            "row_count": int(len(group)),
            "actual_sales": float(actual.sum()),
            "mae": float(absolute_errors.mean()),
            "wape": weighted_absolute_percentage_error(actual, predicted),
            "mean_bias": float(errors.mean()),
            "median_absolute_error": float(np.median(absolute_errors)),
            "p90_absolute_error": float(np.quantile(absolute_errors, 0.90)),
            "zero_sales_share": float((actual == 0).mean()),
        })
        summaries.append(summary)
    return pd.DataFrame(summaries)
