import json

import joblib
import pytest

from src.config import METRICS_PATH, MODEL_PATH


REQUIRED_METRICS = {
    "baseline_mae", "candidate_mae", "candidate_rmse", "candidate_r2",
    "train_date_min", "train_date_max", "test_date_min", "test_date_max",
    "feature_names", "target_name", "model_version", "git_commit",
    "artifact_sha256", "created_at_utc",
}


def test_model_artifacts() -> None:
    if not MODEL_PATH.is_file() or not METRICS_PATH.is_file():
        pytest.fail("Run python -m src.train before pytest")
    model = joblib.load(MODEL_PATH)
    assert model is not None
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    assert REQUIRED_METRICS <= set(metrics)
    assert metrics["candidate_mae"] < metrics["baseline_mae"]
