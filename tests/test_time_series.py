from collections import deque

import numpy as np
import pandas as pd
import pytest

from src.config import BASE_FEATURE_NAMES, HISTORY_LENGTH
from src.train import _validation_windows
from src.time_series import (
    add_history_features,
    croston_sba_forecast,
    fit_tweedie_model,
    forecast_block,
    history_feature_values,
    prepare_model_matrix,
    promotion_sample_weights,
    tsb_forecast,
)


def test_history_features_use_only_prior_observations() -> None:
    history = list(range(1, HISTORY_LENGTH + 1))
    features = history_feature_values(history)

    assert features["lag_1"] == 28
    assert features["lag_7"] == 22
    assert features["lag_28"] == 1
    assert features["seasonal_baseline"] == 11.5
    assert features["rolling_mean_7"] == 25
    assert features["rolling_mean_28"] == 14.5


def test_history_features_reject_incomplete_or_invalid_history() -> None:
    with pytest.raises(ValueError, match="28 prior"):
        history_feature_values([1.0] * 27)
    with pytest.raises(ValueError, match="finite, non-negative"):
        history_feature_values([1.0] * 27 + [-1.0])


def test_training_lags_are_shifted_and_do_not_include_current_sales() -> None:
    frame = pd.DataFrame({
        "date": pd.date_range("2020-01-01", periods=35),
        "store_nbr": [1] * 35,
        "family": ["GROCERY I"] * 35,
        "sales": np.arange(35, dtype=float),
    })

    result = add_history_features(frame)

    assert pd.isna(result.loc[27, "seasonal_baseline"])
    assert result.loc[28, "lag_1"] == 27
    assert result.loc[28, "lag_7"] == 21
    assert result.loc[28, "seasonal_baseline"] == 10.5
    assert result.loc[28, "rolling_mean_7"] == 24


def test_forecast_block_rolls_predictions_not_actual_future_sales() -> None:
    history = deque(range(1, HISTORY_LENGTH + 1), maxlen=HISTORY_LENGTH)
    state = {(1, "GROCERY I"): history}
    base = {name: 0 for name in BASE_FEATURE_NAMES}
    base.update({
        "store_nbr": 1,
        "family": "GROCERY I",
        "city": "Quito",
        "state": "Pichincha",
        "type": "D",
        "cluster": 1,
        "date": pd.Timestamp("2020-01-29"),
        "sales": 999999.0,
    })

    forecast = forecast_block(None, pd.DataFrame([base]), state)

    assert forecast.loc[0, "predicted_sales"] == 11.5
    assert forecast.loc[0, "actual_sales"] == 999999.0
    assert list(state[(1, "GROCERY I")])[-1] == 11.5


def test_direct_forecast_mode_uses_model_output_without_baseline_addition() -> None:
    class FixedModel:
        def predict(self, rows: pd.DataFrame) -> np.ndarray:
            return np.full(len(rows), 5.0)

    history = deque(range(1, HISTORY_LENGTH + 1), maxlen=HISTORY_LENGTH)
    state = {(1, "GROCERY I"): history}
    row = {name: 0 for name in BASE_FEATURE_NAMES}
    row.update({
        "store_nbr": 1,
        "family": "GROCERY I",
        "city": "Quito",
        "state": "Pichincha",
        "type": "D",
        "cluster": 1,
        "date": pd.Timestamp("2020-01-29"),
    })

    forecast = forecast_block(
        FixedModel(),
        pd.DataFrame([row]),
        state,
        prediction_mode="direct",
    )

    assert forecast.loc[0, "predicted_sales"] == 5.0


def test_tweedie_candidate_fits_direct_nonnegative_demand() -> None:
    rows = []
    for day, date in enumerate(pd.date_range("2020-01-01", periods=40)):
        row = {name: 0 for name in BASE_FEATURE_NAMES}
        row.update({
            "date": date,
            "store_nbr": 1,
            "family": "GROCERY I",
            "city": "Quito",
            "state": "Pichincha",
            "type": "D",
            "cluster": 1,
            "sales": float(day % 5),
        })
        rows.append(row)

    training = add_history_features(pd.DataFrame(rows))
    model = fit_tweedie_model(training)
    forecast = model.predict(prepare_model_matrix(training.tail(1)))

    assert model.get_params()["objective"] == "tweedie"
    assert forecast.shape == (1,)
    assert forecast[0] >= 0.0


def test_intermittent_methods_handle_all_zero_and_periodic_demand() -> None:
    assert tsb_forecast([0.0] * 20) == 0.0
    assert croston_sba_forecast([0.0] * 20) == 0.0

    intermittent = [0.0, 0.0, 10.0] * 8
    assert 0.0 < tsb_forecast(intermittent) < 10.0
    assert 0.0 < croston_sba_forecast(intermittent) < 10.0


def test_intermittent_methods_reject_invalid_smoothing_inputs() -> None:
    with pytest.raises(ValueError, match="finite, non-negative"):
        tsb_forecast([1.0, -1.0])
    with pytest.raises(ValueError, match="Smoothing alpha"):
        croston_sba_forecast([1.0, 2.0], alpha=0.0)
    with pytest.raises(ValueError, match="Probability alpha"):
        tsb_forecast([1.0, 0.0], probability_alpha=0.0)


def test_promotion_weights_match_known_future_promotion_share() -> None:
    rows = pd.DataFrame({"onpromotion": [0, 0, 0, 1]})

    weights = promotion_sample_weights(rows, target_promotion_share=0.5)

    assert weights.mean() == pytest.approx(1.0)
    assert (weights[rows["onpromotion"].to_numpy() > 0].mean() * 0.25) == pytest.approx(0.5)


def test_promotion_weights_reject_missing_classes() -> None:
    with pytest.raises(ValueError, match="promoted and non-promoted"):
        promotion_sample_weights(
            pd.DataFrame({"onpromotion": [0, 0]}),
            target_promotion_share=0.5,
        )


def test_validation_windows_cover_exact_calendar_days() -> None:
    dates = pd.date_range("2014-01-01", "2017-08-15").to_numpy()

    windows = _validation_windows(dates)

    assert len(windows) == 5
    for start, end in windows:
        assert len(pd.date_range(start, end, freq="D")) == 16


def test_validation_windows_reject_missing_calendar_days() -> None:
    dates = pd.date_range("2014-01-01", "2017-08-15")
    dates = dates.delete(len(dates) - 5).to_numpy()

    with pytest.raises(ValueError, match="missing calendar dates"):
        _validation_windows(dates)
