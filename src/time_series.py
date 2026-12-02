from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from typing import Literal, Protocol, TypeAlias

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from .config import (
    BASE_FEATURE_NAMES,
    CATEGORICAL_FEATURES,
    FEATURE_NAMES,
    HISTORY_LENGTH,
    NUMERIC_FEATURES,
    RANDOM_STATE,
)


SeriesKey: TypeAlias = tuple[int, str]
HistoryState: TypeAlias = dict[SeriesKey, deque[float]]
LAG_DAYS = (1, 7, 14, 21, 28)


class ModelPredictor(Protocol):
    def predict(self, values: pd.DataFrame) -> np.ndarray: ...


def add_history_features(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"date", "store_nbr", "family", "sales"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"History feature input missing columns: {sorted(missing)}")

    result = frame.sort_values(
        ["date", "store_nbr", "family"]
    ).reset_index(drop=True).copy()
    grouped = result.groupby(["store_nbr", "family"], sort=False, observed=True)["sales"]
    for lag in LAG_DAYS:
        result[f"lag_{lag}"] = grouped.shift(lag)

    result["rolling_mean_7"] = result.groupby(
        ["store_nbr", "family"], sort=False, observed=True
    )["sales"].transform(
        lambda values: values.shift(1).rolling(7, min_periods=7).mean()
    )
    result["rolling_mean_28"] = result.groupby(
        ["store_nbr", "family"], sort=False, observed=True
    )["sales"].transform(
        lambda values: values.shift(1).rolling(28, min_periods=28).mean()
    )
    weekly_lags = result[["lag_7", "lag_14", "lag_21", "lag_28"]]
    result["seasonal_baseline"] = weekly_lags.median(axis=1)
    result.loc[weekly_lags.isna().any(axis=1), "seasonal_baseline"] = np.nan
    return result


def history_feature_values(history: Sequence[float]) -> dict[str, float]:
    if len(history) < HISTORY_LENGTH:
        raise ValueError(
            f"At least {HISTORY_LENGTH} prior daily sales values are required"
        )
    values = np.asarray(list(history)[-HISTORY_LENGTH:], dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Sales history must contain finite, non-negative values")

    same_weekday = values[[0, 7, 14, 21]]
    return {
        "lag_1": float(values[-1]),
        "lag_7": float(values[-7]),
        "lag_14": float(values[-14]),
        "lag_21": float(values[-21]),
        "lag_28": float(values[-28]),
        "rolling_mean_7": float(values[-7:].mean()),
        "rolling_mean_28": float(values.mean()),
        "seasonal_baseline": float(np.median(same_weekday)),
    }


def _validated_demand_history(history: Sequence[float], alpha: float) -> np.ndarray:
    values = np.asarray(list(history), dtype=float)
    if values.size == 0:
        raise ValueError("Demand history must contain at least one observation")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Demand history must contain finite, non-negative values")
    if not 0.0 < alpha <= 1.0:
        raise ValueError("Smoothing alpha must be greater than zero and at most one")
    return values


def tsb_forecast(
    history: Sequence[float],
    demand_alpha: float = 0.1,
    probability_alpha: float = 0.1,
) -> float:
    values = _validated_demand_history(history, demand_alpha)
    if not 0.0 < probability_alpha <= 1.0:
        raise ValueError(
            "Probability alpha must be greater than zero and at most one"
        )
    positive = values[values > 0]
    if positive.size == 0:
        return 0.0

    probability = float(values[0] > 0)
    demand_size = float(positive[0])
    for value in values:
        occurrence = float(value > 0)
        probability += probability_alpha * (occurrence - probability)
        if occurrence:
            demand_size += demand_alpha * (value - demand_size)
    return max(probability * demand_size, 0.0)


def croston_sba_forecast(
    history: Sequence[float],
    alpha: float = 0.1,
) -> float:
    values = _validated_demand_history(history, alpha)
    demand_positions = np.flatnonzero(values > 0)
    if demand_positions.size == 0:
        return 0.0

    first_position = int(demand_positions[0])
    demand_size = float(values[first_position])
    interval = float(first_position + 1)
    previous_position = first_position
    for position in demand_positions[1:]:
        current_position = int(position)
        gap = float(current_position - previous_position)
        demand_size += alpha * (values[current_position] - demand_size)
        interval += alpha * (gap - interval)
        previous_position = current_position
    return max((1.0 - alpha / 2.0) * demand_size / interval, 0.0)


def initialize_history(frame: pd.DataFrame, cutoff: pd.Timestamp) -> HistoryState:
    required = {"date", "store_nbr", "family", "sales"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"History state input missing columns: {sorted(missing)}")
    past = frame.loc[frame["date"] <= cutoff].sort_values("date")
    histories: HistoryState = {}
    for (store_nbr, family), group in past.groupby(
        ["store_nbr", "family"], sort=False, observed=True
    ):
        values = group["sales"].tail(HISTORY_LENGTH).astype(float).tolist()
        if len(values) < HISTORY_LENGTH:
            raise ValueError(
                f"Series {(store_nbr, family)} has fewer than "
                f"{HISTORY_LENGTH} observations before {cutoff.date()}"
            )
        histories[(int(store_nbr), str(family))] = deque(
            values,
            maxlen=HISTORY_LENGTH,
        )
    return histories


def clone_history(histories: HistoryState) -> HistoryState:
    return {
        key: deque(values, maxlen=HISTORY_LENGTH)
        for key, values in histories.items()
    }


def prepare_model_matrix(rows: pd.DataFrame) -> pd.DataFrame:
    missing = set(FEATURE_NAMES).difference(rows.columns)
    if missing:
        raise ValueError(f"Model input missing features: {sorted(missing)}")
    matrix = rows[FEATURE_NAMES].copy()
    for column in CATEGORICAL_FEATURES:
        matrix[column] = matrix[column].astype("category")
    for column in NUMERIC_FEATURES:
        matrix[column] = pd.to_numeric(matrix[column], errors="raise")
    return matrix


def promotion_sample_weights(
    training_rows: pd.DataFrame,
    target_promotion_share: float,
) -> np.ndarray:
    if "onpromotion" not in training_rows.columns:
        raise ValueError("Promotion weights require an onpromotion feature")
    if not 0.0 < target_promotion_share < 1.0:
        raise ValueError("Target promotion share must be between zero and one")

    promoted = training_rows["onpromotion"].to_numpy() > 0
    training_share = float(promoted.mean())
    if not 0.0 < training_share < 1.0:
        raise ValueError("Training rows must contain promoted and non-promoted examples")
    weights = np.where(
        promoted,
        target_promotion_share / training_share,
        (1.0 - target_promotion_share) / (1.0 - training_share),
    )
    return weights / weights.mean()


def fit_residual_model(
    training_rows: pd.DataFrame,
    target_promotion_share: float | None = None,
) -> LGBMRegressor:
    usable = training_rows.dropna(subset=["seasonal_baseline"])
    if usable.empty:
        raise ValueError("No training rows have sufficient sales history")
    model = LGBMRegressor(
        objective="regression_l1",
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        max_bin=127,
        min_child_samples=100,
        reg_lambda=2.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=-1,
        force_col_wise=True,
    )
    matrix = prepare_model_matrix(usable)
    target = usable["sales"].to_numpy() - usable["seasonal_baseline"].to_numpy()
    if target_promotion_share is None:
        model.fit(
            matrix,
            target,
            categorical_feature=CATEGORICAL_FEATURES,
        )
    else:
        model.fit(
            matrix,
            target,
            categorical_feature=CATEGORICAL_FEATURES,
            sample_weight=promotion_sample_weights(
                usable,
                target_promotion_share,
            ),
        )
    return model


def fit_tweedie_model(training_rows: pd.DataFrame) -> LGBMRegressor:
    usable = training_rows.dropna(subset=["seasonal_baseline"])
    if usable.empty:
        raise ValueError("No training rows have sufficient sales history")
    model = LGBMRegressor(
        objective="tweedie",
        tweedie_variance_power=1.5,
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        max_bin=127,
        min_child_samples=100,
        reg_lambda=2.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=-1,
        force_col_wise=True,
    )
    model.fit(
        prepare_model_matrix(usable),
        usable["sales"].to_numpy(),
        categorical_feature=CATEGORICAL_FEATURES,
    )
    return model


def forecast_block(
    model: ModelPredictor | None,
    future_rows: pd.DataFrame,
    histories: HistoryState,
    prediction_mode: Literal["residual", "direct"] = "residual",
) -> pd.DataFrame:
    required = set(BASE_FEATURE_NAMES) | {"date"}
    missing = required.difference(future_rows.columns)
    if missing:
        raise ValueError(f"Forecast input missing columns: {sorted(missing)}")
    if future_rows.empty:
        return pd.DataFrame()

    ordered = future_rows.sort_values(
        ["date", "store_nbr", "family"]
    ).reset_index(drop=True)
    output: list[dict[str, object]] = []
    for _, day_rows in ordered.groupby("date", sort=True, observed=True):
        model_rows: list[dict[str, object]] = []
        baselines: list[float] = []
        keys: list[SeriesKey] = []
        for row in day_rows.to_dict("records"):
            key = (int(row["store_nbr"]), str(row["family"]))
            if key not in histories:
                raise ValueError(f"No historical sales are available for series {key}")
            history = histories[key]
            history_features = history_feature_values(history)
            baselines.append(history_features["seasonal_baseline"])
            keys.append(key)
            model_rows.append({
                **{name: row[name] for name in BASE_FEATURE_NAMES},
                **history_features,
            })

        baseline_values = np.asarray(baselines, dtype=float)
        if model is None:
            predictions = np.maximum(baseline_values, 0.0)
        else:
            model_predictions = model.predict(
                prepare_model_matrix(pd.DataFrame(model_rows))
            )
            if prediction_mode == "residual":
                model_predictions = baseline_values + model_predictions
            predictions = np.maximum(model_predictions, 0.0)

        for row, key, baseline, prediction in zip(
            day_rows.to_dict("records"),
            keys,
            baseline_values,
            predictions,
        ):
            histories[key].append(float(prediction))
            record: dict[str, object] = {
                "date": row["date"],
                "store_nbr": key[0],
                "family": key[1],
                "predicted_sales": float(prediction),
                "seasonal_baseline": float(baseline),
                "onpromotion": row["onpromotion"],
                "is_holiday": row["is_holiday"],
                "is_payday": row["is_payday"],
            }
            if "sales" in row:
                record["actual_sales"] = row["sales"]
            output.append(record)

    return pd.DataFrame(output)
