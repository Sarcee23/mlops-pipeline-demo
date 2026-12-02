import numpy as np
import pandas as pd

from src.evaluation import build_holdout_predictions, weighted_absolute_percentage_error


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
