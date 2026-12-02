import argparse
import csv
import hashlib
import logging
import math
import os
from collections.abc import Iterator
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from azure.cosmos import CosmosClient, PartitionKey


CSV_COLUMNS = (
    "Date",
    "Product_ID",
    "Base_Sales",
    "Marketing_Campaign",
    "Marketing_Effect",
    "Seasonal_Trend",
    "Seasonal_Effect",
    "Price",
    "Discount",
    "Competitor_Price",
    "Stock_Availability",
    "Public_Holiday",
    "Demand",
)
LOCAL_COSMOS_KEY = (
    "C2y6yDjf5/R+ob0N8A7Cgv30VRDJIWEHLM+4QDU5DE2nQ9nDuVTqobD4b8mGGyPMb"
    "IZnqyMsEcaGQy67XIw/Jw=="
)
BATCH_SIZE = 100
logger = logging.getLogger(__name__)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _csv_files_by_content(input_dir: Path) -> dict[str, list[Path]]:
    if not input_dir.is_dir():
        raise FileNotFoundError(
            f"Input directory does not exist: {input_dir}. Run ingestion.py first."
        )

    files_by_hash: dict[str, list[Path]] = defaultdict(list)
    for path in sorted(input_dir.iterdir()):
        if path.is_file() and path.suffix.lower() == ".csv":
            files_by_hash[_sha256_file(path)].append(path)
    return dict(files_by_hash)


def _read_csv_rows(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if (
            reader.fieldnames is None
            or len(reader.fieldnames) != len(CSV_COLUMNS)
            or set(reader.fieldnames) != set(CSV_COLUMNS)
        ):
            raise ValueError(
                f"{path} has an unexpected CSV header. "
                f"Expected: {', '.join(CSV_COLUMNS)}"
            )

        for row_number, row in enumerate(reader, start=1):
            raw_record: dict[str, Any] = {
                column: row.get(column) for column in CSV_COLUMNS
            }
            if None in row:
                raw_record["_extra_values"] = row[None]
            yield row_number, raw_record


def _required_text(raw: dict[str, Any], column: str) -> str:
    value = raw.get(column)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{column} is required")
    return value.strip()


def _integer(raw: dict[str, Any], column: str) -> int:
    value = _required_text(raw, column)
    try:
        return int(value)
    except ValueError as error:
        raise ValueError(f"{column} must be an integer") from error


def _number(raw: dict[str, Any], column: str) -> float:
    value = _required_text(raw, column)
    try:
        result = float(value)
    except ValueError as error:
        raise ValueError(f"{column} must be numeric") from error
    if not math.isfinite(result):
        raise ValueError(f"{column} must be finite")
    return result


def normalize_record(raw: dict[str, Any]) -> dict[str, Any]:
    if "_extra_values" in raw:
        raise ValueError("Row has extra CSV values")

    date_text = _required_text(raw, "Date")
    try:
        parsed_date = date.fromisoformat(date_text)
    except ValueError as error:
        raise ValueError("Date must use YYYY-MM-DD format") from error
    normalized_date = parsed_date.isoformat()
    if normalized_date != date_text:
        raise ValueError("Date must use YYYY-MM-DD format")

    holiday_text = _required_text(raw, "Public_Holiday").lower()
    if holiday_text not in {"true", "false"}:
        raise ValueError("Public_Holiday must be True or False")

    return {
        "date": normalized_date,
        "product_id": _required_text(raw, "Product_ID"),
        "base_sales": _integer(raw, "Base_Sales"),
        "marketing_campaign": _required_text(raw, "Marketing_Campaign"),
        "marketing_effect": _number(raw, "Marketing_Effect"),
        "seasonal_trend": _required_text(raw, "Seasonal_Trend"),
        "seasonal_effect": _number(raw, "Seasonal_Effect"),
        "price": _number(raw, "Price"),
        "discount": _number(raw, "Discount"),
        "competitor_price": _number(raw, "Competitor_Price"),
        "stock_availability": _integer(raw, "Stock_Availability"),
        "public_holiday": holiday_text == "true",
        "demand": _integer(raw, "Demand"),
    }


def deduplicate_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique_records: list[dict[str, Any]] = []
    identities: set[str] = set()
    for record in records:
        identity_values = [
            str(record[field])
            for field in (
                "date",
                "product_id",
                "base_sales",
                "marketing_campaign",
                "marketing_effect",
                "seasonal_trend",
                "seasonal_effect",
                "price",
                "discount",
                "competitor_price",
                "stock_availability",
                "public_holiday",
                "demand",
            )
        ]
        identity = "\u001f".join(identity_values)
        if identity in identities:
            continue
        identities.add(identity)
        unique_records.append(record)
    return unique_records


def _row_id(identity: str) -> str:
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _upsert_documents(
    container: Any,
    documents: list[dict[str, Any]],
    layer_name: str | None = None,
) -> int:
    documents_by_partition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for document in documents:
        documents_by_partition[document["product_id"]].append(document)

    completed = 0
    next_progress_report = 2500
    for product_id, partition_documents in documents_by_partition.items():
        for start in range(0, len(partition_documents), BATCH_SIZE):
            batch = partition_documents[start : start + BATCH_SIZE]
            operations = [("upsert", (document,)) for document in batch]
            container.execute_item_batch(
                batch_operations=operations,
                partition_key=product_id,
            )
            completed += len(batch)
            if layer_name and (
                completed >= next_progress_report or completed == len(documents)
            ):
                print(
                    f"{layer_name}: upserted {completed:,} "
                    f"of {len(documents):,} documents"
                )
                next_progress_report = completed + 2500

    return len(documents)


def _build_gold_documents(silver_container: Any) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    query = "SELECT * FROM c"

    for record in silver_container.query_items(
        query=query,
        enable_cross_partition_query=True,
        max_item_count=1000,
    ):
        key = (record["date"], record["product_id"])
        aggregate = groups.setdefault(
            key,
            {
                "count": 0,
                "total_demand": 0,
                "sums": defaultdict(float),
                "public_holiday_count": 0,
                "marketing_campaign_counts": defaultdict(int),
                "seasonal_trend_counts": defaultdict(int),
            },
        )
        aggregate["count"] += 1
        aggregate["total_demand"] += record["demand"]
        for field in (
            "base_sales",
            "marketing_effect",
            "seasonal_effect",
            "price",
            "discount",
            "competitor_price",
            "stock_availability",
        ):
            aggregate["sums"][field] += record[field]
        aggregate["public_holiday_count"] += int(record["public_holiday"])
        aggregate["marketing_campaign_counts"][
            record["marketing_campaign"]
        ] += 1
        aggregate["seasonal_trend_counts"][record["seasonal_trend"]] += 1

    generated_at = datetime.now(timezone.utc).isoformat()
    gold_documents = []
    for (record_date, product_id), aggregate in groups.items():
        count = aggregate["count"]
        averages = {
            f"average_{field}": round(total / count, 4)
            for field, total in aggregate["sums"].items()
        }
        gold_documents.append(
            {
                "id": _row_id(f"{record_date}:{product_id}"),
                "product_id": product_id,
                "date": record_date,
                "record_count": count,
                "total_demand": aggregate["total_demand"],
                **averages,
                "public_holiday_count": aggregate["public_holiday_count"],
                "marketing_campaign_counts": dict(
                    aggregate["marketing_campaign_counts"]
                ),
                "seasonal_trend_counts": dict(aggregate["seasonal_trend_counts"]),
                "generated_at": generated_at,
            }
        )
    return gold_documents


def run_medallion(input_dir: Path) -> dict[str, int]:
    files_by_hash = _csv_files_by_content(input_dir)
    cosmos_client = CosmosClient(
        os.getenv("COSMOS_ENDPOINT", "http://localhost:8081"),
        credential=os.getenv("COSMOS_KEY", LOCAL_COSMOS_KEY),
        enable_endpoint_discovery=False,
    )
    try:
        database = cosmos_client.create_database_if_not_exists(
            id=os.getenv("COSMOS_DATABASE", "day2_lab")
        )
        containers = {
            layer: database.create_container_if_not_exists(
                id=layer,
                partition_key=PartitionKey(path="/product_id"),
            )
            for layer in ("bronze", "silver", "gold")
        }

        if not files_by_hash:
            print(f"No CSV files found in {input_dir}.")
            return {"bronze": 0, "silver": 0, "gold": 0, "invalid": 0}

        counts = {"bronze": 0, "silver": 0, "gold": 0, "invalid": 0}
        for content_hash, source_paths in files_by_hash.items():
            source_files = sorted(path.name for path in source_paths)
            silver_documents: list[dict[str, Any]] = []

            for path in source_paths:
                bronze_documents = []
                for row_number, raw_record in _read_csv_rows(path):
                    raw_product_id = raw_record.get("Product_ID")
                    product_id = (
                        raw_product_id.strip()
                        if isinstance(raw_product_id, str) and raw_product_id.strip()
                        else "__unknown__"
                    )
                    bronze_documents.append(
                        {
                            "id": _row_id(f"{path.name}:{row_number}"),
                            "product_id": product_id,
                            "source_blob": path.name,
                            "source_hash": content_hash,
                            "row_number": row_number,
                            "raw_data": raw_record,
                        }
                    )

                    if path != source_paths[0]:
                        continue
                    try:
                        normalized = normalize_record(raw_record)
                    except ValueError as error:
                        counts["invalid"] += 1
                        logger.warning(
                            "Skipping invalid Silver row %s in %s: %s",
                            row_number,
                            path.name,
                            error,
                        )
                        continue

                    silver_documents.append(
                        {
                            "id": _row_id(f"{content_hash}:{row_number}"),
                            **normalized,
                            "source_hash": content_hash,
                            "source_files": source_files,
                            "row_number": row_number,
                        }
                    )

                counts["bronze"] += _upsert_documents(
                    containers["bronze"], bronze_documents, "Bronze"
                )

            counts["silver"] += _upsert_documents(
                containers["silver"],
                deduplicate_records(silver_documents),
                "Silver",
            )

        print("Building Gold product/day aggregates from Silver...")
        gold_documents = _build_gold_documents(containers["silver"])
        counts["gold"] = _upsert_documents(
            containers["gold"], gold_documents, "Gold"
        )
        return counts
    finally:
        cosmos_client.close()


def main() -> None:
    default_input_dir = Path(__file__).resolve().parent / "data" / "ingested"
    parser = argparse.ArgumentParser(
        description="Build Bronze, Silver, and Gold Cosmos DB containers."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=default_input_dir,
        help=f"Folder containing ingested CSV files (default: {default_input_dir})",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    counts = run_medallion(args.input_dir)
    print(
        "Upserted documents - "
        f"Bronze: {counts['bronze']}, "
        f"Silver: {counts['silver']}, "
        f"Gold: {counts['gold']}, "
        f"invalid rows skipped from Silver: {counts['invalid']}"
    )


if __name__ == "__main__":
    main()
