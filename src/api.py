from __future__ import annotations

import os
import calendar
import math
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any

import joblib
import jwt
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query

from .auth import require_prediction_role, verify_jwt
from .config import METRICS_PATH, MODEL_PATH
from .schemas import PredictionRequest, PredictionResponse
from .time_series import history_feature_values, prepare_model_matrix


class AppState:
    model: Any = None
    metrics: dict[str, Any] | None = None


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Missing model artifact: {MODEL_PATH}")
    if not METRICS_PATH.is_file():
        raise RuntimeError(f"Missing metrics artifact: {METRICS_PATH}")
    try:
        state.model = joblib.load(MODEL_PATH)
        import json
        state.metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except Exception as error:
        raise RuntimeError("Corrupted model or metrics artifact") from error
    if "JWT_SECRET_KEY" not in os.environ:
        raise RuntimeError("JWT_SECRET_KEY is not configured")
    yield
    state.model = None
    state.metrics = None


app = FastAPI(title="Favorita Demand Forecast API", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, bool | str]:
    loaded = state.model is not None and state.metrics is not None
    return {"status": "ok" if loaded else "degraded", "model_loaded": loaded}


@app.post("/predict", response_model=PredictionResponse)
def predict(
    request: PredictionRequest,
    payload: dict[str, Any] = Depends(verify_jwt),
) -> PredictionResponse:
    payload = require_prediction_role(payload)
    allowed_stores = payload.get("allowed_stores")
    if allowed_stores is not None:
        allowed = {int(value) for value in allowed_stores}
        if request.store_nbr not in allowed:
            raise HTTPException(status_code=403, detail="Store is outside the token scope")

    is_payday = request.is_payday
    if is_payday is None:
        is_payday = int(
            request.date.day == 15
            or request.date.day == calendar.monthrange(request.date.year, request.date.month)[1]
        )
    is_weekend = request.is_weekend
    if is_weekend is None:
        is_weekend = int(request.date.weekday() >= 5)

    row = {
        "store_nbr": request.store_nbr,
        "onpromotion": request.onpromotion,
        "cluster": request.cluster,
        "year": request.date.year,
        "month": request.date.month,
        "day": request.date.day,
        "dayofweek": request.date.weekday(),
        "is_weekend": is_weekend,
        "is_payday": is_payday,
        "is_holiday": request.is_holiday,
        "dayofyear_sin": math.sin(
            2 * math.pi * (request.date.timetuple().tm_yday - 1)
            / (366 if calendar.isleap(request.date.year) else 365)
        ),
        "dayofyear_cos": math.cos(
            2 * math.pi * (request.date.timetuple().tm_yday - 1)
            / (366 if calendar.isleap(request.date.year) else 365)
        ),
        "family": request.family,
        "city": request.city,
        "state": request.state,
        "type": request.type,
        "cluster": request.cluster,
    }
    if state.model is None or state.metrics is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    history_features = history_feature_values(request.sales_history)
    model_input = prepare_model_matrix(pd.DataFrame([{**row, **history_features}]))
    residual_prediction = float(state.model.predict(model_input)[0])
    prediction = max(
        0.0,
        history_features["seasonal_baseline"] + residual_prediction,
    )
    buffers = state.metrics.get("inventory_buffer_by_series", {})
    buffer_key = f"{request.store_nbr}|{request.family}"
    inventory_buffer = max(
        0.0,
        float(buffers.get(buffer_key, state.metrics.get("underforecast_p90", 0.0))),
    )
    recommended_inventory = prediction + inventory_buffer
    demand_risk = "HIGH" if request.onpromotion > 0 or is_payday or request.is_holiday else "NORMAL"
    return PredictionResponse(
        prediction=round(prediction, 4),
        recommended_inventory=round(recommended_inventory, 4),
        demand_risk=demand_risk,
        model_version=str(state.metrics["model_version"]),
    )


@app.post("/dev/token")
def mint_dev_token(
    role: str = Query(default="viewer"),
    store_nbr: int | None = Query(default=None),
) -> dict[str, str]:
    if os.environ.get("APP_ENV", "test").lower() not in {"dev", "test"}:
        raise HTTPException(status_code=404, detail="Dev token minting is disabled")
    if role not in {"viewer", "admin"}:
        raise HTTPException(status_code=422, detail="role must be viewer or admin")
    if "JWT_SECRET_KEY" not in os.environ:
        raise RuntimeError("JWT_SECRET_KEY is not configured")
    payload: dict[str, Any] = {
        "sub": "ci-test",
        "role": role,
        "exp": datetime.now(timezone.utc) + timedelta(hours=1),
    }
    if store_nbr is not None:
        payload["allowed_stores"] = [store_nbr]
    token = jwt.encode(payload, os.environ["JWT_SECRET_KEY"], algorithm="HS256")
    return {"access_token": token}
