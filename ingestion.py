import argparse
from pathlib import Path, PurePosixPath

from blob_storage import get_blob_container_client


def ingest_csv_blobs(output_dir: Path) -> int:
    container = get_blob_container_client()
    csv_blobs = [
        blob.name
        for blob in container.list_blobs()
        if PurePosixPath(blob.name.replace("\\", "/")).suffix.lower() == ".csv"
    ]

    if not csv_blobs:
        print(f"No CSV blobs found in container '{container.container_name}'.")
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    for blob_name in csv_blobs:
        local_filename = PurePosixPath(blob_name.replace("\\", "/")).name
        if not local_filename:
            continue

        destination = output_dir / local_filename
        temporary_file = destination.with_suffix(destination.suffix + ".part")
        with temporary_file.open("wb") as output_file:
            container.download_blob(blob_name).readinto(output_file)
        temporary_file.replace(destination)
        print(f"Ingested {blob_name} -> {destination}")

    return len(csv_blobs)


def main() -> None:
    default_output_dir = Path(__file__).resolve().parent / "data" / "ingested"
    parser = argparse.ArgumentParser(
        description="Download CSV blobs from Azure Blob Storage to a local folder."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_output_dir,
        help=f"Local destination (default: {default_output_dir})",
    )
    args = parser.parse_args()
    ingest_csv_blobs(args.output_dir)


if __name__ == "__main__":
    main()
