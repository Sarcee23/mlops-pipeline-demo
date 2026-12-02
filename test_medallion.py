import tempfile
import unittest
from pathlib import Path
from typing import Any

from medallion import (
    _build_gold_documents,
    _csv_files_by_content,
    _upsert_documents,
    deduplicate_records,
    normalize_record,
)


def sample_record(**overrides: Any) -> dict[str, str]:
    record = {
        "Date": "2023-01-01",
        "Product_ID": "P001",
        "Base_Sales": "65",
        "Marketing_Campaign": "Social Media",
        "Marketing_Effect": "1.634",
        "Seasonal_Trend": "Spring",
        "Seasonal_Effect": "1.0",
        "Price": "73.49",
        "Discount": "0.078",
        "Competitor_Price": "64.17",
        "Stock_Availability": "491",
        "Public_Holiday": "False",
        "Demand": "60570",
    }
    record.update(overrides)
    return record


class FakeContainer:
    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        self.rows = rows or []
        self.batches: list[tuple[str, list[Any]]] = []

    def query_items(self, **kwargs: Any) -> list[dict[str, Any]]:
        return self.rows

    def execute_item_batch(
        self, batch_operations: list[Any], partition_key: str
    ) -> None:
        self.batches.append((partition_key, batch_operations))


class MedallionTests(unittest.TestCase):
    def test_duplicate_silver_records_are_removed(self) -> None:
        normalized = normalize_record(sample_record())
        duplicate = dict(normalized)
        records = [
            {**normalized, "source_hash": "first"},
            {**duplicate, "source_hash": "second"},
            normalize_record(sample_record(Demand="999")),
        ]

        deduplicated = deduplicate_records(records)

        self.assertEqual(len(deduplicated), 2)
    def test_normalize_record_converts_types_and_rejects_bad_rows(self) -> None:
        normalized = normalize_record(sample_record())
        self.assertEqual(normalized["date"], "2023-01-01")
        self.assertEqual(normalized["base_sales"], 65)
        self.assertIs(normalized["public_holiday"], False)

        with self.assertRaisesRegex(ValueError, "Public_Holiday"):
            normalize_record(sample_record(Public_Holiday="maybe"))
        with self.assertRaisesRegex(ValueError, "extra CSV values"):
            normalize_record(sample_record(_extra_values=["unexpected"]))

    def test_identical_csv_files_share_a_content_group(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            input_dir = Path(temporary_directory)
            (input_dir / "upload-one.csv").write_text("same data", encoding="utf-8")
            (input_dir / "upload-two.csv").write_text("same data", encoding="utf-8")
            (input_dir / "other.csv").write_text("different", encoding="utf-8")

            grouped_files = _csv_files_by_content(input_dir)

        self.assertEqual(sorted(len(paths) for paths in grouped_files.values()), [1, 2])

    def test_gold_aggregates_by_product_and_date(self) -> None:
        records = [
            {
                "date": "2023-01-01",
                "product_id": "P001",
                "demand": 10,
                "public_holiday": False,
                "marketing_campaign": "TV",
                "seasonal_trend": "Winter",
                "base_sales": 3,
                "marketing_effect": 1.2,
                "seasonal_effect": 1.0,
                "price": 5.0,
                "discount": 0.1,
                "competitor_price": 4.5,
                "stock_availability": 9,
            },
            {
                "date": "2023-01-01",
                "product_id": "P001",
                "demand": 20,
                "public_holiday": True,
                "marketing_campaign": "TV",
                "seasonal_trend": "Winter",
                "base_sales": 5,
                "marketing_effect": 1.4,
                "seasonal_effect": 1.2,
                "price": 7.0,
                "discount": 0.2,
                "competitor_price": 6.5,
                "stock_availability": 7,
            },
        ]

        gold = _build_gold_documents(FakeContainer(records))[0]

        self.assertEqual(gold["total_demand"], 30)
        self.assertEqual(gold["record_count"], 2)
        self.assertEqual(gold["average_base_sales"], 4)
        self.assertEqual(gold["public_holiday_count"], 1)

    def test_upserts_batch_per_partition_within_cosmos_limit(self) -> None:
        container = FakeContainer()
        documents = [
            {"id": str(index), "product_id": "P001" if index < 205 else "P002"}
            for index in range(210)
        ]

        upserted = _upsert_documents(container, documents)

        self.assertEqual(upserted, len(documents))
        self.assertEqual(sum(len(batch) for _, batch in container.batches), 210)
        self.assertTrue(all(len(batch) <= 100 for _, batch in container.batches))


if __name__ == "__main__":
    unittest.main()
