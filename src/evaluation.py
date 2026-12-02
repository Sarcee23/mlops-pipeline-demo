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
