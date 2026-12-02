from pathlib import Path
import os


ROOT_DIR = Path(__file__).resolve().parent.parent
BRONZE_DIR = ROOT_DIR / "data" / "bronze"
SILVER_DIR = ROOT_DIR / "data" / "silver"
GOLD_DIR = ROOT_DIR / "data" / "gold"
ARTIFACT_DIR = ROOT_DIR / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "model.joblib"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"
HOLDOUT_PREDICTIONS_PATH = ARTIFACT_DIR / "holdout_predictions.csv.gz"
SILVER_TRAIN_PATH = SILVER_DIR / "train_features.csv"
GOLD_PATH = GOLD_DIR / "forecast.csv"

TARGET_NAME = "sales"
NUMERIC_FEATURES = [
    "onpromotion",
    "year",
    "month",
    "day",
    "dayofweek",
    "is_weekend",
    "is_payday",
    "is_holiday",
    "dayofyear_sin",
    "dayofyear_cos",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_21",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28",
    "seasonal_baseline",
]
CATEGORICAL_FEATURES = ["store_nbr", "family", "city", "state", "type", "cluster"]
FEATURE_NAMES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
BASE_FEATURE_NAMES = [
    "onpromotion",
    "year",
    "month",
    "day",
    "dayofweek",
    "is_weekend",
    "is_payday",
    "is_holiday",
    "dayofyear_sin",
    "dayofyear_cos",
    "store_nbr",
    "family",
    "city",
    "state",
    "type",
    "cluster",
]
HISTORY_LENGTH = 28
FORECAST_HORIZON_DAYS = 16
ROLLING_VALIDATION_FOLDS = 5
ROLLING_FOLD_SPACING_DAYS = 56
TRAINING_WINDOW_DAYS = 730
MODEL_VERSION = "v2.0.0"
RANDOM_STATE = 42


def jwt_secret() -> str:
    return os.environ["JWT_SECRET_KEY"]
