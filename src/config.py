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
    "store_nbr",
    "onpromotion",
    "cluster",
    "year",
    "month",
    "day",
    "dayofweek",
    "is_weekend",
    "is_payday",
    "is_holiday",
    "dcoilwtico",
]
CATEGORICAL_FEATURES = ["family", "city", "state", "type"]
FEATURE_NAMES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
MODEL_VERSION = "v1.0.0"
RANDOM_STATE = 42


def jwt_secret() -> str:
    return os.environ["JWT_SECRET_KEY"]
