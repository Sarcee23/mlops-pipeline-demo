from __future__ import annotations

from collections import defaultdict

import pandas as pd
import pytest

from src.cosmos_store import (
    _persist_bronze,
    _persist_frame,
    _queue_upserts,
    _upsert_partitioned,
)


class FakeContainer:
    def __init__(self, status_code: int = 201) -> None:
        self.status_code = status_code
        self.calls: list[tuple[object, list[dict[str, object]]]] = []

    def execute_item_batch(
        self,
        batch_operations: list[tuple[str, tuple[dict[str, object]]]],
        partition_key: object,
    ) -> list[dict[str, int]]:
        documents = [operation[1][0] for operation in batch_operations]
        self.calls.append((partition_key, documents))
        return [{"statusCode": self.status_code} for _ in documents]


def test_batches_are_limited_and_use_one_partition_key() -> None:
    container = FakeContainer()
    documents = [
        {"id": str(index), "partition_key": "a" if index < 101 else "b"}
        for index in range(102)
    ]

    assert _upsert_partitioned(container, documents, "partition_key") == 102
    assert [len(documents) for _, documents in container.calls] == [100, 1, 1]
    assert all(
        all(document["partition_key"] == partition for document in documents)
        for partition, documents in container.calls
    )


def test_streamed_rows_fill_batches_across_chunks() -> None:
    container = FakeContainer()
    pending = defaultdict(list)
    first_chunk = [
        {"id": str(index), "partition_key": "a"}
        for index in range(125)
    ]
    second_chunk = [
        {"id": str(index), "partition_key": "a"}
        for index in range(125, 250)
    ]

    assert _queue_upserts(container, pending, first_chunk, "partition_key") == 100
    assert _queue_upserts(container, pending, second_chunk, "partition_key") == 100
    assert _queue_upserts(
        container,
        pending,
        [],
        "partition_key",
        flush_partial=True,
    ) == 50
    assert [len(documents) for _, documents in container.calls] == [100, 100, 50]


def test_upsert_batch_failure_is_reported() -> None:
    container = FakeContainer(status_code=429)

    with pytest.raises(RuntimeError, match="status 429"):
        _upsert_partitioned(
            container,
            [{"id": "row-1", "partition_key": "a"}],
            "partition_key",
        )


def test_persist_frame_converts_dates_and_uses_stable_ids() -> None:
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2017-01-01", "2017-01-02"]),
            "store_nbr": [1, 1],
            "family": ["GROCERY I", "GROCERY I"],
            "sales": [2.5, 3.0],
        }
    )
    first_container = FakeContainer()
    second_container = FakeContainer()

    assert _persist_frame(first_container, frame, "silver") == 2
    assert _persist_frame(second_container, frame, "silver") == 2
    first_documents = first_container.calls[0][1]
    second_documents = second_container.calls[0][1]
    assert [document["date"] for document in first_documents] == [
        "2017-01-01T00:00:00",
        "2017-01-02T00:00:00",
    ]
    assert [document["id"] for document in first_documents] == [
        document["id"] for document in second_documents
    ]


def test_persist_bronze_keeps_raw_csv_values(tmp_path) -> None:
    bronze_dir = tmp_path / "bronze"
    bronze_dir.mkdir()
    (bronze_dir / "train.csv").write_text(
        "id,date,store_nbr,sales\n1,2017-01-01,2,4.0\n",
        encoding="utf-8",
    )
    container = FakeContainer()

    assert _persist_bronze(container, bronze_dir) == 1
    document = container.calls[0][1][0]
    assert document["source_file"] == "train.csv"
    assert document["raw_data"] == {
        "id": "1",
        "date": "2017-01-01",
        "store_nbr": "2",
        "sales": "4.0",
    }
