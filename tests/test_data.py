import pandas as pd

from src.config import BRONZE_DIR
from src.data_pipeline import build_silver


def test_silver_contract() -> None:
    frame = build_silver(BRONZE_DIR)
    assert {"date", "store_nbr", "family", "sales", "dcoilwtico", "is_holiday"} <= set(frame.columns)
    assert frame["sales"].notna().all()
    assert (frame["sales"] >= 0).all()
    assert not frame.duplicated(["date", "store_nbr", "family"]).any()

    unique_dates = pd.Series(frame["date"].drop_duplicates().sort_values())
    split = int(len(unique_dates) * 0.80)
    train_max = unique_dates.iloc[split - 1]
    test_min = unique_dates.iloc[split]
    assert train_max < test_min
