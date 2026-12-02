from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd

from .config import BRONZE_DIR, SILVER_TRAIN_PATH


TRAIN_COLUMNS = {"id", "date", "store_nbr", "family", "sales", "onpromotion"}
TEST_COLUMNS = {"id", "date", "store_nbr", "family", "onpromotion"}
STORE_COLUMNS = {"store_nbr", "city", "state", "type", "cluster"}


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def _validate_frame(df: pd.DataFrame, required: set[str], name: str) -> pd.DataFrame:
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{name} missing required columns: {sorted(missing)}")

    result = df.copy()
    result["date"] = pd.to_datetime(result["date"], errors="raise")
    result["store_nbr"] = pd.to_numeric(result["store_nbr"], errors="raise").astype("int64")
    result["onpromotion"] = pd.to_numeric(result["onpromotion"], errors="raise").astype("int64")
    if "sales" in required:
        result["sales"] = pd.to_numeric(result["sales"], errors="raise")
        if result["sales"].isna().any():
            raise ValueError("sales contains null values")
        if (result["sales"] < 0).any():
            raise ValueError("sales contains negative values")

    duplicate_mask = result.duplicated(["date", "store_nbr", "family"], keep=False)
    if duplicate_mask.any():
        raise ValueError("Duplicate (date, store_nbr, family) keys found")
    return result


def _holiday_features(
    dates: pd.Series,
    stores: pd.DataFrame,
    holidays_path: Path,
) -> pd.Series:
    holidays = _read_csv(holidays_path)
    required = {"date", "type", "locale", "locale_name", "transferred"}
    missing = required.difference(holidays.columns)
    if missing:
        raise ValueError(f"holidays_events.csv missing columns: {sorted(missing)}")

    holidays["date"] = pd.to_datetime(holidays["date"], errors="raise")
    holidays = holidays[~holidays["transferred"].astype(str).str.lower().isin({"true", "1", "yes"})]

    national_dates = set(holidays.loc[holidays["locale"].str.lower() == "national", "date"])
    regional = holidays.loc[holidays["locale"].str.lower() == "regional"]
    local = holidays.loc[holidays["locale"].str.lower() == "local"]
    regional_map: dict[str, set[pd.Timestamp]] = {}
    local_map: dict[str, set[pd.Timestamp]] = {}
    for state, group in regional.groupby("locale_name"):
        regional_map[str(state)] = set(group["date"])
    for city, group in local.groupby("locale_name"):
        local_map[str(city)] = set(group["date"])

    return pd.Series(
        [
            int(
                pd.Timestamp(date) in national_dates
                or pd.Timestamp(date) in regional_map.get(str(state), set())
                or pd.Timestamp(date) in local_map.get(str(city), set())
            )
            for date, state, city in zip(dates, stores["state"], stores["city"])
        ],
        index=dates.index,
    )


def build_silver(bronze_dir: Path = BRONZE_DIR) -> pd.DataFrame:
    train = _validate_frame(_read_csv(bronze_dir / "train.csv"), TRAIN_COLUMNS, "train.csv")
    stores = _read_csv(bronze_dir / "stores.csv")
    missing_store_columns = STORE_COLUMNS.difference(stores.columns)
    if missing_store_columns:
        raise ValueError(f"stores.csv missing columns: {sorted(missing_store_columns)}")
    stores = stores.copy()
    stores["store_nbr"] = pd.to_numeric(stores["store_nbr"], errors="raise").astype("int64")

    frame = train.merge(stores, on="store_nbr", how="left", validate="many_to_one")
    if frame[["city", "state", "type", "cluster"]].isna().any().any():
        raise ValueError("Store enrichment contains missing values")

    oil = _read_csv(bronze_dir / "oil.csv")
    if not {"date", "dcoilwtico"}.issubset(oil.columns):
        raise ValueError("oil.csv must contain date and dcoilwtico")
    oil["date"] = pd.to_datetime(oil["date"], errors="raise")
    oil["dcoilwtico"] = pd.to_numeric(oil["dcoilwtico"], errors="coerce")
    oil = oil.sort_values("date").drop_duplicates("date")
    oil["dcoilwtico"] = oil["dcoilwtico"].ffill().bfill()
    frame = frame.merge(oil, on="date", how="left", validate="many_to_one")
    frame["dcoilwtico"] = frame["dcoilwtico"].ffill().bfill()
    if frame["dcoilwtico"].isna().any():
        raise ValueError("Oil feature could not be populated")

    frame["year"] = frame["date"].dt.year
    frame["month"] = frame["date"].dt.month
    frame["day"] = frame["date"].dt.day
    frame["dayofweek"] = frame["date"].dt.dayofweek
    frame["is_weekend"] = (frame["dayofweek"] >= 5).astype("int64")
    frame["is_payday"] = ((frame["day"] == 15) | (frame["day"] == frame["date"].dt.days_in_month)).astype("int64")
    frame["is_holiday"] = _holiday_features(frame["date"], frame, bronze_dir / "holidays_events.csv")

    result = frame.sort_values(["date", "store_nbr", "family"]).reset_index(drop=True)
    SILVER_TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(SILVER_TRAIN_PATH, index=False)
    return result


def build_test_silver(bronze_dir: Path = BRONZE_DIR) -> pd.DataFrame:
    test = _validate_frame(_read_csv(bronze_dir / "test.csv"), TEST_COLUMNS, "test.csv")
    stores = _read_csv(bronze_dir / "stores.csv")
    missing_store_columns = STORE_COLUMNS.difference(stores.columns)
    if missing_store_columns:
        raise ValueError(f"stores.csv missing columns: {sorted(missing_store_columns)}")
    stores = stores.copy()
    stores["store_nbr"] = pd.to_numeric(stores["store_nbr"], errors="raise").astype("int64")
    frame = test.merge(stores, on="store_nbr", how="left", validate="many_to_one")
    if frame[["city", "state", "type", "cluster"]].isna().any().any():
        raise ValueError("Store enrichment contains missing values")

    oil = _read_csv(bronze_dir / "oil.csv")
    if not {"date", "dcoilwtico"}.issubset(oil.columns):
        raise ValueError("oil.csv must contain date and dcoilwtico")
    oil["date"] = pd.to_datetime(oil["date"], errors="raise")
    oil["dcoilwtico"] = pd.to_numeric(oil["dcoilwtico"], errors="coerce")
    oil = oil.sort_values("date").drop_duplicates("date")
    oil["dcoilwtico"] = oil["dcoilwtico"].ffill().bfill()
    frame = frame.merge(oil, on="date", how="left", validate="many_to_one")
    frame = frame.sort_values(["date", "store_nbr", "family"]).reset_index(drop=True)
    frame["dcoilwtico"] = frame["dcoilwtico"].ffill().bfill()
    if frame["dcoilwtico"].isna().any():
        raise ValueError("Oil feature could not be populated")

    frame["year"] = frame["date"].dt.year
    frame["month"] = frame["date"].dt.month
    frame["day"] = frame["date"].dt.day
    frame["dayofweek"] = frame["date"].dt.dayofweek
    frame["is_weekend"] = (frame["dayofweek"] >= 5).astype("int64")
    frame["is_payday"] = ((frame["day"] == 15) | (frame["day"] == frame["date"].dt.days_in_month)).astype("int64")
    frame["is_holiday"] = _holiday_features(frame["date"], frame, bronze_dir / "holidays_events.csv")
    return frame


def source_checksum(bronze_dir: Path = BRONZE_DIR) -> str:
    digest = hashlib.sha256()
    for path in sorted(bronze_dir.glob("*.csv")):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bronze-dir", type=Path, default=BRONZE_DIR)
    args = parser.parse_args()
    result = build_silver(args.bronze_dir)
    print(f"Silver rows: {len(result):,}")
    print(f"Silver file: {SILVER_TRAIN_PATH}")


if __name__ == "__main__":
    main()
