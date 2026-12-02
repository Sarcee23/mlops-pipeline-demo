import numpy as np
import pandas as pd

from src.evaluation import (
    add_demand_density_segment,
    build_holdout_predictions,
    summarize_forecast_groups,
    weighted_absolute_percentage_error,
)


def test_holdout_predictions_are_labeled_and_nonnegative() -> None:
    holdout = pd.DataFrame({
        "date": pd.to_datetime(["2017-01-01", "2017-01-02"]),
        "store_nbr": [1, 1],
        "family": ["GROCERY I", "GROCERY I"],
        "sales": [10.0, 0.0],
        "onpromotion": [0, 1],
        "is_holiday": [0, 0],
        "is_payday": [0, 0],
    })

    report = build_holdout_predictions(
        holdout,
        np.array([8.0, -2.0]),
        np.array([5.0, 5.0]),
    )

    assert report["predicted_sales"].tolist() == [8.0, 0.0]
    assert report["forecast_error"].tolist() == [-2.0, 0.0]
    assert report["absolute_error"].tolist() == [2.0, 0.0]
    assert report["actual_sales"].tolist() == [10.0, 0.0]


def test_wape_handles_zero_actual_sales() -> None:
    assert weighted_absolute_percentage_error(
        pd.Series([0.0, 0.0]),
        np.array([1.0, 2.0]),
    ) is None


def test_demand_density_uses_only_history_before_cutoff() -> None:
    history = pd.DataFrame({
        "date": pd.to_datetime([
            "2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04",
            "2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04",
            "2020-01-05",
        ]),
        "store_nbr": [1] * 9,
        "family": ["SPARSE"] * 5 + ["REGULAR"] * 4,
        "sales": [0.0, 0.0, 0.0, 10.0, 1000.0, 2.0, 3.0, 4.0, 0.0],
    })
    predictions = pd.DataFrame({
        "store_nbr": [1, 1],
        "family": ["SPARSE", "REGULAR"],
        "actual_sales": [0.0, 0.0],
        "predicted_sales": [0.0, 0.0],
    })

    result = add_demand_density_segment(
        predictions,
        history,
        pd.Timestamp("2020-01-04"),
        window_days=4,
    )

    assert result["demand_density_segment"].tolist() == ["intermittent", "regular"]


def test_group_summary_reports_wape_and_errors_without_zero_division() -> None:
    predictions = pd.DataFrame({
        "family": ["ACTIVE", "ACTIVE", "SPARSE"],
        "actual_sales": [10.0, 0.0, 0.0],
        "predicted_sales": [8.0, 2.0, 1.0],
    })

    summary = summarize_forecast_groups(predictions, ["family"]).set_index("family")

    assert summary.loc["ACTIVE", "row_count"] == 2
    assert summary.loc["ACTIVE", "wape"] == 0.4
    assert summary.loc["ACTIVE", "mae"] == 2.0
    assert pd.isna(summary.loc["SPARSE", "wape"])
    assert summary.loc["SPARSE", "zero_sales_share"] == 1.0
