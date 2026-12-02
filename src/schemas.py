from datetime import date
from typing import Annotated

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    date: date
    store_nbr: int = Field(ge=1)
    family: str = Field(min_length=1)
    onpromotion: int = Field(ge=0)
    city: str = Field(min_length=1)
    state: str = Field(min_length=1)
    type: str = Field(min_length=1)
    cluster: int = Field(ge=0)
    is_holiday: int = Field(ge=0, le=1)
    is_payday: int | None = Field(default=None, ge=0, le=1)
    is_weekend: int | None = Field(default=None, ge=0, le=1)
    sales_history: list[Annotated[float, Field(ge=0, allow_inf_nan=False)]] = Field(
        min_length=28,
        max_length=28,
        description=(
            "The previous 28 daily sales values for this store-family, "
            "oldest first and ending the day before the forecast date."
        ),
    )


class PredictionResponse(BaseModel):
    prediction: float
    recommended_inventory: float
    demand_risk: str
    model_version: str
