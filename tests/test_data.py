import pandas as pd
import pytest

from src.config import BRONZE_DIR
from src.data_pipeline import _validate_complete_daily_panel, build_silver


def test_silver_contract() -> None:
    frame = build_silver(BRONZE_DIR)
    assert {
        "date", "store_nbr", "family", "sales", "is_holiday",
        "dayofyear_sin", "dayofyear_cos",
    } <= set(frame.columns)
    assert "dcoilwtico" not in frame.columns
    assert frame["sales"].notna().all()
    assert (frame["sales"] >= 0).all()
    assert not frame.duplicated(["date", "store_nbr", "family"]).any()
    expected_dates = pd.date_range(frame["date"].min(), frame["date"].max(), freq="D")
    assert pd.DatetimeIndex(frame["date"].drop_duplicates().sort_values()).equals(expected_dates)
    closed_days = frame[frame["date"].dt.strftime("%m-%d") == "12-25"]
    assert len(closed_days) == 4 * 54 * 33
    assert (closed_days["sales"] == 0).all()

    unique_dates = pd.Series(frame["date"].drop_duplicates().sort_values())
    split = int(len(unique_dates) * 0.80)
    train_max = unique_dates.iloc[split - 1]
    test_min = unique_dates.iloc[split]
    assert train_max < test_min


def test_daily_panel_rejects_missing_store_family_rows() -> None:
    frame = pd.DataFrame({
        "date": pd.to_datetime([
            "2020-01-01", "2020-01-01", "2020-01-02",
        ]),
        "store_nbr": [1, 1, 1],
        "family": ["GROCERY I", "PRODUCE", "GROCERY I"],
    })

    with pytest.raises(ValueError, match="incomplete store-family rows"):
        _validate_complete_daily_panel(frame)
