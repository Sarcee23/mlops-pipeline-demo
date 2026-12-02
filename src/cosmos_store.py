from __future__ import annotations

import hashlib
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
from azure.cosmos import CosmosClient, PartitionKey


LOCAL_COSMOS_KEY = (
    "C2y6yDjf5/R+ob0N8A7Cgv30VRDJIWEHLM+4QDU5DE2nQ9nDuVTqobD4b8mGGyPMb"
    "IZnqyMsEcaGQy67XIw/Jw=="
)
BATCH_SIZE = 100
FRAME_CHUNK_SIZE = 2_000
CSV_CHUNK_SIZE = 2_000


def _client_and_containers() -> tuple[CosmosClient, dict[str, Any]]:
    client = CosmosClient(
        os.getenv("COSMOS_ENDPOINT", "http://localhost:8081/"),
        credential=os.getenv("COSMOS_KEY", LOCAL_COSMOS_KEY),
        enable_endpoint_discovery=False,
    )
    database = client.create_database_if_not_exists(
        id=os.getenv("COSMOS_DATABASE", "favorita_forecasting")
    )
    containers = {
        "bronze": database.create_container_if_not_exists(
            id="bronze",
            partition_key=PartitionKey(path="/partition_key"),
        ),
        "silver": database.create_container_if_not_exists(
            id="silver",
            partition_key=PartitionKey(path="/store_nbr"),
        ),
        "gold": database.create_container_if_not_exists(
            id="gold",
            partition_key=PartitionKey(path="/store_nbr"),
        ),
    }
    return client, containers


def _file_checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_id(*parts: object) -> str:
    identity = "\x1f".join(str(part) for part in parts)
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _json_value(value: Any) -> Any:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if not isinstance(value, (str, bytes)) and pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def _upsert_partitioned(
    container: Any,
    documents: list[dict[str, Any]],
    partition_field: str,
) -> int:
    by_partition: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for document in documents:
        by_partition[document[partition_field]].append(document)

    completed = 0
    for partition_key, partition_documents in by_partition.items():
        for start in range(0, len(partition_documents), BATCH_SIZE):
            batch = partition_documents[start : start + BATCH_SIZE]
            _execute_batch(container, partition_key, batch)
            completed += len(batch)
    return completed


def _execute_batch(
    container: Any,
    partition_key: Any,
    batch: list[dict[str, Any]],
) -> None:
    results = container.execute_item_batch(
        batch_operations=[("upsert", (document,)) for document in batch],
        partition_key=partition_key,
    )
    for result in results:
        status_code = result.get("statusCode")
        if status_code is not None and not 200 <= status_code < 300:
            raise RuntimeError(f"Cosmos DB upsert failed with status {status_code}")


def _queue_upserts(
    container: Any,
    pending: dict[Any, list[dict[str, Any]]],
    documents: list[dict[str, Any]],
    partition_field: str,
    flush_partial: bool = False,
) -> int:
    for document in documents:
        pending[document[partition_field]].append(document)

    completed = 0
    for partition_key in list(pending):
        queued = pending[partition_key]
        batch_count = (
            len(queued)
            if flush_partial
            else len(queued) // BATCH_SIZE * BATCH_SIZE
        )
        for start in range(0, batch_count, BATCH_SIZE):
            batch = queued[start : start + BATCH_SIZE]
            _execute_batch(container, partition_key, batch)
            completed += len(batch)
        if batch_count:
            del queued[:batch_count]
        if not queued:
            del pending[partition_key]
    return completed


def _bronze_partition(source_name: str, row: dict[str, Any]) -> str:
    if row.get("store_nbr"):
        partition = str(row["store_nbr"])
    elif row.get("date"):
        partition = str(row["date"])[:7]
    else:
        partition = "all"
    return f"{source_name}:{partition}"


def _persist_bronze(container: Any, bronze_dir: Path) -> int:
    if not bronze_dir.is_dir():
        raise FileNotFoundError(f"Bronze directory does not exist: {bronze_dir}")

    completed = 0
    pending: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for path in sorted(bronze_dir.glob("*.csv")):
        source_hash = _file_checksum(path)
        row_number = 0
        for chunk in pd.read_csv(
            path,
            dtype=str,
            keep_default_na=False,
            chunksize=CSV_CHUNK_SIZE,
        ):
            documents = []
            for row in chunk.to_dict(orient="records"):
                row_number += 1
                documents.append(
                    {
                        "id": _stable_id(path.name, source_hash, row_number),
                        "partition_key": _bronze_partition(path.stem, row),
                        "source_file": path.name,
                        "source_hash": source_hash,
                        "row_number": row_number,
                        "raw_data": row,
                    }
                )
            completed += _queue_upserts(
                container,
                pending,
                documents,
                "partition_key",
            )
        completed += _queue_upserts(
            container,
            pending,
            [],
            "partition_key",
            flush_partial=True,
        )
        print(f"Bronze: upserted {row_number:,} rows from {path.name}")
    return completed


def _persist_frame(
    container: Any,
    frame: pd.DataFrame,
    layer: str,
) -> int:
    completed = 0
    pending: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for start in range(0, len(frame), FRAME_CHUNK_SIZE):
        documents = []
        for row in frame.iloc[start : start + FRAME_CHUNK_SIZE].to_dict(
            orient="records"
        ):
            document = {
                key: _json_value(value)
                for key, value in row.items()
            }
            document["id"] = _stable_id(
                document["date"],
                document["store_nbr"],
                document["family"],
            )
            documents.append(document)

        completed += _queue_upserts(
            container,
            pending,
            documents,
            "store_nbr",
        )
        if completed % 100_000 < FRAME_CHUNK_SIZE or completed == len(frame):
            print(f"{layer.title()}: upserted {completed:,} of {len(frame):,} rows")
    completed += _queue_upserts(
        container,
        pending,
        [],
        "store_nbr",
        flush_partial=True,
    )
    if completed:
        print(f"{layer.title()}: upserted {completed:,} of {len(frame):,} rows")
    return completed


def persist_input_layers(bronze_dir: Path, silver_frame: pd.DataFrame) -> None:
    client, containers = _client_and_containers()
    bronze_count = _persist_bronze(containers["bronze"], bronze_dir)
    silver_count = _persist_frame(containers["silver"], silver_frame, "silver")
    print(
        f"Cosmos DB input layers complete: "
        f"Bronze {bronze_count:,}, Silver {silver_count:,}"
    )


def persist_gold(gold_frame: pd.DataFrame) -> None:
    _, containers = _client_and_containers()
    gold_count = _persist_frame(containers["gold"], gold_frame, "gold")
    print(f"Cosmos DB Gold layer complete: {gold_count:,} rows")
