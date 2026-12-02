import json

import joblib
import pytest
from lightgbm import LGBMRegressor

from src.config import METRICS_PATH, MODEL_PATH


REQUIRED_METRICS = {
    "baseline_mae", "candidate_mae", "candidate_rmse", "candidate_r2",
    "train_date_min", "train_date_max", "test_date_min", "test_date_max",
    "feature_names", "target_name", "model_version", "git_commit",
    "artifact_sha256", "created_at_utc",
    "validation_method", "validation_folds", "forecast_horizon_days",
    "baseline_name", "model_name", "training_window_days",
    "family_metrics", "demand_density_metrics",
    "promotion_metrics",
}


def test_model_artifacts() -> None:
    if not MODEL_PATH.is_file() or not METRICS_PATH.is_file():
        pytest.fail("Run python -m src.train before pytest")
    model = joblib.load(MODEL_PATH)
    assert isinstance(model, LGBMRegressor)
    assert model.get_params()["objective"] == "regression_l1"
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    assert REQUIRED_METRICS <= set(metrics)
    assert metrics["candidate_mae"] < metrics["baseline_mae"]
    assert metrics["forecast_horizon_days"] == 16
    assert metrics["training_window_days"] == 730
    assert len(metrics["validation_folds"]) >= 3
    assert {row["demand_density_segment"] for row in metrics["demand_density_metrics"]} == {
        "intermittent",
        "regular",
    }
    assert {row["promotion_status"] for row in metrics["promotion_metrics"]} == {
        "promotion",
        "no_promotion",
    }
