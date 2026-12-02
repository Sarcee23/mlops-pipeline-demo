from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from .config import (
    FEATURE_NAMES,
    GOLD_PATH,
    METRICS_PATH,
    MODEL_PATH,
)
from .data_pipeline import build_test_silver, source_checksum


def build_gold() -> pd.DataFrame:
    if not MODEL_PATH.is_file() or not METRICS_PATH.is_file():
        raise RuntimeError("Training artifacts are missing")
    model = joblib.load(MODEL_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    frame = build_test_silver()
    predicted = model.predict(frame[FEATURE_NAMES])
    predicted_demand = pd.Series(predicted, index=frame.index).clip(lower=0)
    residual_std = float(metrics["holdout_residual_std"])
    uplift = 1.0 + 0.15 * frame["is_payday"] + 0.10 * frame["is_holiday"]
    recommended = predicted_demand + 1.65 * residual_std * uplift

    batch_id = uuid.uuid4().hex
    pipeline_run_id = uuid.uuid4().hex
    created_at = datetime.now(timezone.utc).isoformat()
    gold = pd.DataFrame({
        "batch_id": batch_id,
        "pipeline_run_id": pipeline_run_id,
        "feature_version": "v1.0.0",
        "model_version": metrics["model_version"],
        "source_checksum": source_checksum(),
        "created_at": created_at,
        "date": frame["date"].dt.strftime("%Y-%m-%d"),
        "store_nbr": frame["store_nbr"],
        "family": frame["family"],
        "onpromotion": frame["onpromotion"],
        "is_payday": frame["is_payday"],
        "is_holiday": frame["is_holiday"],
        "predicted_demand": predicted_demand.round(4),
        "recommended_inventory": recommended.round(4),
        "demand_risk": [
            "HIGH" if promotion > 0 or payday == 1 or holiday == 1 else "NORMAL"
            for promotion, payday, holiday in zip(
                frame["onpromotion"], frame["is_payday"], frame["is_holiday"]
            )
        ],
    })
    GOLD_PATH.parent.mkdir(parents=True, exist_ok=True)
    gold.to_csv(GOLD_PATH, index=False)
    print(f"Gold rows: {len(gold):,}")
    print(f"Gold file: {GOLD_PATH}")
    return gold


if __name__ == "__main__":
    build_gold()
