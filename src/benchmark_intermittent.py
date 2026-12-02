from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import (
    ARTIFACT_DIR,
    HOLDOUT_PREDICTIONS_PATH,
    METRICS_PATH,
    SILVER_TRAIN_PATH,
    TRAINING_WINDOW_DAYS,
)
from .evaluation import summarize_forecast_groups, weighted_absolute_percentage_error
from .time_series import croston_sba_forecast, tsb_forecast


def _score(frame: pd.DataFrame, prediction_column: str) -> dict[str, float | None]:
    if frame.empty:
        raise ValueError("Cannot score an empty forecast segment")
    actual = frame["actual_sales"]
    predicted = frame[prediction_column].to_numpy(dtype=float)
    errors = predicted - actual.to_numpy(dtype=float)
    absolute_errors = np.abs(errors)
    return {
        "row_count": int(len(frame)),
        "actual_sales": float(actual.sum()),
        "mae": float(absolute_errors.mean()),
        "wape": weighted_absolute_percentage_error(actual, predicted),
        "mean_bias": float(errors.mean()),
        "median_absolute_error": float(np.median(absolute_errors)),
        "p90_absolute_error": float(np.quantile(absolute_errors, 0.90)),
    }


def _group_metrics(
    frame: pd.DataFrame,
    prediction_column: str,
    group_columns: list[str],
) -> list[dict[str, object]]:
    grouped = frame.copy()
    grouped["predicted_sales"] = grouped[prediction_column]
    return summarize_forecast_groups(
        grouped,
        group_columns,
    ).to_dict(orient="records")


def _relative_wape_reduction(
    current: float | None,
    candidate: float | None,
) -> float | None:
    if current is None or candidate is None or current == 0:
        return None
    return (current - candidate) / current


def benchmark_intermittent_methods() -> dict[str, object]:
    if not HOLDOUT_PREDICTIONS_PATH.is_file() or not METRICS_PATH.is_file():
        raise FileNotFoundError(
            "Current out-of-fold artifacts are required; run `python -m src.train` first"
        )
    if not SILVER_TRAIN_PATH.is_file():
        raise FileNotFoundError(
            f"Silver training data is missing: {SILVER_TRAIN_PATH}"
        )

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    predictions = pd.read_csv(HOLDOUT_PREDICTIONS_PATH, parse_dates=["date"])
    history = pd.read_csv(
        SILVER_TRAIN_PATH,
        usecols=["date", "store_nbr", "family", "sales", "onpromotion"],
        parse_dates=["date"],
    )
    if "demand_density_segment" not in predictions:
        raise ValueError(
            "Out-of-fold predictions lack cutoff-safe demand segments; retrain first"
        )

    fold_definitions = {
        int(fold["fold"]): pd.Timestamp(fold["validation_start"])
        for fold in metrics["validation_folds"]
    }
    if set(predictions["validation_fold"].unique()) != set(fold_definitions):
        raise ValueError("Prediction folds do not match the metrics artifact")

    fold_predictions: list[pd.DataFrame] = []
    fold_results: list[dict[str, object]] = []
    promotion_regimes: list[dict[str, object]] = []
    for fold_number, fold_rows in predictions.groupby(
        "validation_fold",
        sort=True,
    ):
        fold_number = int(fold_number)
        validation_start = fold_definitions[fold_number]
        origin = validation_start - pd.Timedelta(days=1)
        history_start = origin - pd.Timedelta(days=TRAINING_WINDOW_DAYS - 1)
        training_history = history.loc[
            history["date"].between(history_start, origin)
        ]
        intermittent_rows = fold_rows.loc[
            fold_rows["demand_density_segment"] == "intermittent"
        ]
        intermittent_keys = set(zip(
            intermittent_rows["store_nbr"].astype(int),
            intermittent_rows["family"].astype(str),
        ))
        history_keys = pd.MultiIndex.from_frame(
            training_history[["store_nbr", "family"]]
        )
        intermittent_history = training_history.loc[
            history_keys.isin(intermittent_keys)
        ]
        model_states: dict[tuple[int, str], tuple[float, float]] = {}
        for key, series in intermittent_history.groupby(
            ["store_nbr", "family"],
            sort=False,
            observed=True,
        ):
            history_values = series.sort_values("date")["sales"].astype(float).tolist()
            model_states[(int(key[0]), str(key[1]))] = (
                tsb_forecast(history_values),
                croston_sba_forecast(history_values),
            )

        if set(model_states) != intermittent_keys:
            missing = sorted(intermittent_keys.difference(model_states))
            raise ValueError(
                f"Intermittent series lack training history in fold {fold_number}: "
                f"{missing[:5]}"
            )

        evaluated = fold_rows.copy()
        evaluated["tsb_hybrid_prediction"] = evaluated["predicted_sales"]
        evaluated["croston_sba_hybrid_prediction"] = evaluated["predicted_sales"]
        intermittent_indexes = intermittent_rows.index
        intermittent_keys_in_order = zip(
            intermittent_rows["store_nbr"].astype(int),
            intermittent_rows["family"].astype(str),
        )
        evaluated.loc[
            intermittent_indexes,
            "tsb_hybrid_prediction",
        ] = [
            model_states[key][0]
            for key in intermittent_keys_in_order
        ]
        intermittent_keys_in_order = zip(
            intermittent_rows["store_nbr"].astype(int),
            intermittent_rows["family"].astype(str),
        )
        evaluated.loc[
            intermittent_indexes,
            "croston_sba_hybrid_prediction",
        ] = [
            model_states[key][1]
            for key in intermittent_keys_in_order
        ]
        fold_predictions.append(evaluated)

        training_promotion_share = float(
            (training_history["onpromotion"] > 0).mean()
        )
        validation_promotion_share = float(
            (fold_rows["onpromotion"] > 0).mean()
        )
        promotion_regimes.append({
            "fold": fold_number,
            "validation_start": validation_start.date().isoformat(),
            "training_promotion_row_share": training_promotion_share,
            "validation_promotion_row_share": validation_promotion_share,
            "promotion_share_change": (
                validation_promotion_share - training_promotion_share
            ),
        })

        fold_result: dict[str, object] = {
            "fold": fold_number,
            "validation_start": validation_start.date().isoformat(),
            "current": _score(fold_rows, "predicted_sales"),
            "tsb_hybrid": _score(evaluated, "tsb_hybrid_prediction"),
            "croston_sba_hybrid": _score(
                evaluated,
                "croston_sba_hybrid_prediction",
            ),
            "intermittent_current": _score(
                intermittent_rows,
                "predicted_sales",
            ),
            "intermittent_tsb": _score(
                evaluated.loc[
                    evaluated["demand_density_segment"] == "intermittent"
                ],
                "tsb_hybrid_prediction",
            ),
            "intermittent_croston_sba": _score(
                evaluated.loc[
                    evaluated["demand_density_segment"] == "intermittent"
                ],
                "croston_sba_hybrid_prediction",
            ),
        }
        fold_results.append(fold_result)
        print(
            f"Fold {fold_number}: current WAPE={fold_result['current']['wape']:.4f}, "
            f"TSB hybrid WAPE={fold_result['tsb_hybrid']['wape']:.4f}, "
            f"Croston-SBA hybrid WAPE="
            f"{fold_result['croston_sba_hybrid']['wape']:.4f}"
        )

    evaluated = pd.concat(fold_predictions, ignore_index=True)
    methods = {
        "current": "predicted_sales",
        "tsb_hybrid": "tsb_hybrid_prediction",
        "croston_sba_hybrid": "croston_sba_hybrid_prediction",
    }
    overall = {
        name: _score(evaluated, column)
        for name, column in methods.items()
    }
    segment_metrics = {
        name: _group_metrics(
            evaluated,
            column,
            ["demand_density_segment"],
        )
        for name, column in methods.items()
    }
    family_metrics = {
        name: _group_metrics(evaluated, column, ["family"])
        for name, column in methods.items()
    }
    promotion_view = evaluated.assign(
        promotion_status=np.where(
            evaluated["onpromotion"] > 0,
            "promotion",
            "no_promotion",
        )
    )
    promotion_metrics = {
        name: _group_metrics(promotion_view, column, ["promotion_status"])
        for name, column in methods.items()
    }

    result: dict[str, object] = {
        "benchmark": "Intermittent demand methods replacing only intermittent series",
        "training_window_days": TRAINING_WINDOW_DAYS,
        "zero_sales_threshold": 0.5,
        "smoothing_alpha": 0.1,
        "overall": overall,
        "relative_wape_reduction_vs_current": {
            name: _relative_wape_reduction(
                overall["current"]["wape"],
                overall[name]["wape"],
            )
            for name in ("tsb_hybrid", "croston_sba_hybrid")
        },
        "folds": fold_results,
        "demand_density_metrics": segment_metrics,
        "family_metrics": family_metrics,
        "promotion_metrics": promotion_metrics,
        "promotion_regimes": promotion_regimes,
    }
    output_path = ARTIFACT_DIR / "intermittent_benchmark.json"
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "overall": overall,
        "relative_wape_reduction_vs_current": result[
            "relative_wape_reduction_vs_current"
        ],
        "promotion_regimes": promotion_regimes,
        "results_path": str(output_path),
    }, indent=2))
    return result


if __name__ == "__main__":
    benchmark_intermittent_methods()
