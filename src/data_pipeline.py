from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .config import BRONZE_DIR, SILVER_TRAIN_PATH


TRAIN_COLUMNS = {"id", "date", "store_nbr", "family", "sales", "onpromotion"}
TEST_COLUMNS = {"id", "date", "store_nbr", "family", "onpromotion"}
STORE_COLUMNS = {"store_nbr", "city", "state", "type", "cluster"}


def _add_calendar_features(frame: pd.DataFrame) -> pd.DataFrame:
    frame["year"] = frame["date"].dt.year
    frame["month"] = frame["date"].dt.month
    frame["day"] = frame["date"].dt.day
    frame["dayofweek"] = frame["date"].dt.dayofweek
    frame["is_weekend"] = (frame["dayofweek"] >= 5).astype("int64")
    frame["is_payday"] = (
        (frame["day"] == 15)
        | (frame["day"] == frame["date"].dt.days_in_month)
    ).astype("int64")
    days_in_year = np.where(frame["date"].dt.is_leap_year, 366, 365)
    day_position = frame["date"].dt.dayofyear - 1
    frame["dayofyear_sin"] = np.sin(2 * np.pi * day_position / days_in_year)
    frame["dayofyear_cos"] = np.cos(2 * np.pi * day_position / days_in_year)
    return frame


def _restore_closed_christmas_dates(
    frame: pd.DataFrame,
    stores: pd.DataFrame,
    holidays_path: Path,
) -> pd.DataFrame:
    calendar = pd.date_range(frame["date"].min(), frame["date"].max(), freq="D")
    missing_dates = calendar.difference(pd.DatetimeIndex(frame["date"].unique()))
    if missing_dates.empty:
        return frame

    holidays = _read_csv(holidays_path)
    holidays["date"] = pd.to_datetime(holidays["date"], errors="raise")
    national_holidays = set(
        holidays.loc[
            (holidays["locale"].str.lower() == "national")
            & (~holidays["transferred"].astype(str).str.lower().isin({"true", "1", "yes"})),
            "date",
        ]
    )
    unexpected = [
        missing
        for missing in missing_dates
        if missing not in national_holidays
        or (missing.month, missing.day) != (12, 25)
    ]
    if unexpected:
        dates = [value.date().isoformat() for value in unexpected]
        raise ValueError(
            "Training data has missing calendar dates not identified as closed "
            f"Christmas days: {dates}"
        )

    series_keys = frame[["store_nbr", "family"]].drop_duplicates()
    templates = series_keys.merge(
        stores,
        on="store_nbr",
        how="left",
        validate="many_to_one",
    )
    closures: list[pd.DataFrame] = []
    for missing in missing_dates:
        closed = templates.copy()
        closed["id"] = pd.NA
        closed["date"] = missing
        closed["sales"] = 0.0
        closed["onpromotion"] = 0
        closures.append(closed)
    return pd.concat([frame, *closures], ignore_index=True)


def _validate_complete_daily_panel(frame: pd.DataFrame) -> None:
    expected_rows = len(frame[["store_nbr", "family"]].drop_duplicates())
    rows_by_date = frame.groupby("date", observed=True).size()
    incomplete = rows_by_date[rows_by_date != expected_rows]
    if not incomplete.empty:
        dates = [value.date().isoformat() for value in incomplete.index]
        raise ValueError(
            "Training data has incomplete store-family rows on dates: "
            f"{dates[:10]}"
        )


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

    frame = _restore_closed_christmas_dates(
        frame,
        stores,
        bronze_dir / "holidays_events.csv",
    )
    _validate_complete_daily_panel(frame)
    frame = _add_calendar_features(frame)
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

    frame = frame.sort_values(["date", "store_nbr", "family"]).reset_index(drop=True)
    frame = _add_calendar_features(frame)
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
    parser.add_argument(
        "--cosmos",
        action="store_true",
        help="Also persist the Bronze and Silver layers to Cosmos DB",
    )
    args = parser.parse_args()
    result = build_silver(args.bronze_dir)
    if args.cosmos:
        from .cosmos_store import persist_input_layers

        persist_input_layers(args.bronze_dir, result)
    print(f"Silver rows: {len(result):,}")
    print(f"Silver file: {SILVER_TRAIN_PATH}")


if __name__ == "__main__":
    main()
