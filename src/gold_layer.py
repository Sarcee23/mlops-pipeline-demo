from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from .config import (
    GOLD_PATH,
    METRICS_PATH,
    MODEL_PATH,
    SILVER_TRAIN_PATH,
)
from .data_pipeline import build_silver, build_test_silver, source_checksum
from .time_series import forecast_block, initialize_history


def build_gold(persist_to_cosmos: bool = False) -> pd.DataFrame:
    if not MODEL_PATH.is_file() or not METRICS_PATH.is_file():
        raise RuntimeError("Training artifacts are missing")
    model = joblib.load(MODEL_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    frame = build_test_silver()
    if not SILVER_TRAIN_PATH.is_file():
        build_silver()
    history_frame = pd.read_csv(
        SILVER_TRAIN_PATH,
        usecols=["date", "store_nbr", "family", "sales"],
        parse_dates=["date"],
    )
    cutoff = history_frame["date"].max()
    histories = initialize_history(history_frame, cutoff)
    forecasts = forecast_block(model, frame, histories)
    predicted_demand = forecasts["predicted_sales"].clip(lower=0)

    series_buffers = metrics.get("inventory_buffer_by_series", {})
    global_buffer = max(0.0, float(metrics.get("underforecast_p90", 0.0)))
    recommended = [
        demand + max(
            0.0,
            float(series_buffers.get(
                f"{int(store_nbr)}|{family}",
                global_buffer,
            )),
        )
        for demand, store_nbr, family in zip(
            predicted_demand,
            frame["store_nbr"],
            frame["family"],
        )
    ]

    batch_id = uuid.uuid4().hex
    pipeline_run_id = uuid.uuid4().hex
    created_at = datetime.now(timezone.utc).isoformat()
    gold = pd.DataFrame({
        "batch_id": batch_id,
        "pipeline_run_id": pipeline_run_id,
        "feature_version": "v2.0.0",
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
        "recommended_inventory": pd.Series(recommended, index=frame.index).round(4),
        "demand_risk": [
            "HIGH" if promotion > 0 or payday == 1 or holiday == 1 else "NORMAL"
            for promotion, payday, holiday in zip(
                frame["onpromotion"], frame["is_payday"], frame["is_holiday"]
            )
        ],
    })
    GOLD_PATH.parent.mkdir(parents=True, exist_ok=True)
    gold.to_csv(GOLD_PATH, index=False)
    if persist_to_cosmos:
        from .cosmos_store import persist_gold

        persist_gold(gold)
    print(f"Gold rows: {len(gold):,}")
    print(f"Gold file: {GOLD_PATH}")
    return gold


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cosmos",
        action="store_true",
        help="Also persist the Gold forecasts to Cosmos DB",
    )
    build_gold(persist_to_cosmos=parser.parse_args().cosmos)
