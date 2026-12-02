# Azure CSV Medallion Pipeline

This project implements an automated ingestion and processing workflow using FastAPI, Azure Blob Storage, Azure Cosmos DB, and the Medallion architecture.

## Architecture overview

```mermaid
flowchart LR
    C[Client or Swagger UI] -->|Multipart CSV| API[FastAPI POST /upload]
    API -->|Validate role and .csv| RBAC[Data Engineer RBAC check]
    RBAC -->|Upload blob| B[(Azure Blob Storage)]
    B -->|List and download CSV blobs| I[ingestion.py]
    I -->|Local files| D[data/ingested]
    D -->|Read and transform| M[medallion.py]
    M -->|Raw rows| BR[(Cosmos Bronze)]
    M -->|Clean typed deduplicated rows| SI[(Cosmos Silver)]
    SI -->|Product/date aggregation| GO[(Cosmos Gold)]
    GO --> ML[ML Engineer]
    SI --> DA[Data Analyst]
```

## End-to-end workflow

```mermaid
sequenceDiagram
    participant User
    participant API as FastAPI
    participant Blob as Blob Storage
    participant Ingestion as ingestion.py
    participant Cosmos as Cosmos DB

    User->>API: POST /upload with CSV
    API->>API: Check role and .csv extension
    API->>Blob: Upload UUID-prefixed blob
    Blob-->>API: Blob metadata
    API-->>User: HTTP 201 response
    User->>Ingestion: Run ingestion.py
    Ingestion->>Blob: List and download CSV blobs
    Ingestion-->>Ingestion: Save data/ingested files
    User->>Cosmos: Run medallion.py
    Cosmos->>Cosmos: Create bronze, silver, and gold containers
    Cosmos->>Cosmos: Bronze stores raw rows
    Cosmos->>Cosmos: Silver validates and deduplicates
    Cosmos->>Cosmos: Gold aggregates Silver data
```

## Components

### `main.py`

- Starts FastAPI.
- Provides `POST /upload`.
- Provides `GET /roles` for the configured RBAC policy.
- Provides `GET /access-check` for permission verification.
- Requires `data_engineer` for uploads.

### `rbac.py`

Defines three roles:

- **Data Engineer:** upload and all Medallion-layer access.
- **Data Analyst:** Silver and Gold read access.
- **ML Engineer:** Gold read access only.

See [RBAC.md](./RBAC.md).

### `blob_storage.py`

Creates the configured Blob container when absent and supplies the `ContainerClient`.

Environment variables:

```text
AZURE_STORAGE_CONNECTION_STRING
AZURE_STORAGE_CONTAINER_NAME
```

If they are unset, the local Azurite development defaults are used.

### `ingestion.py`

- Lists every Blob in the configured container.
- Selects names with a `.csv` suffix.
- Downloads files into `data/ingested/`.
- Uses a `.part` temporary file and replaces the destination after the download completes.

### `medallion.py`

Reads ingested CSV files and loads three Cosmos DB containers.

```mermaid
flowchart TD
    CSV[Ingested CSV] --> HEADER{13 required columns?}
    HEADER -->|No| RAW[Keep raw data in Bronze]
    HEADER -->|Yes| RAW
    RAW --> VALID{Required values valid?}
    VALID -->|No| SKIP[Skip invalid Silver row]
    VALID -->|Yes| NORM[Normalize date, numbers, booleans, text]
    NORM --> DUP{Exact duplicate seen?}
    DUP -->|Yes| SKIP
    DUP -->|No| SILVER[(Silver container)]
    SILVER --> GROUP[Group by product_id and date]
    GROUP --> GOLD[(Gold container)]
```

## Medallion containers

### Bronze

- Stores raw CSV field values.
- Includes source blob name, source content hash, and row number.
- Uses `/product_id` as its partition key.
- Invalid values remain available for diagnosis.

### Silver

- Validates the required column set.
- Rejects missing required text values.
- Converts dates to ISO `YYYY-MM-DD`.
- Converts numeric fields to integers or floats.
- Converts `Public_Holiday` to a boolean.
- Removes duplicate normalized records.
- Uses `/product_id` as its partition key.

### Gold

- Groups Silver records by product and date.
- Calculates record count, total demand, averages, holiday counts, and campaign/season counts.
- Uses `/product_id` as its partition key.

## Cosmos loading behavior

The pipeline creates deterministic document IDs and uses upserts, so rerunning it updates the same logical records.

Documents are grouped by partition key and sent in batches of at most 100.

Configuration:

```text
COSMOS_ENDPOINT
COSMOS_KEY
COSMOS_DATABASE
```

The default is the local Cosmos emulator and database `day2_lab`.

## Windows setup

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Start Azurite:

```powershell
npx azurite --silent --location .
```

Start FastAPI:

```powershell
python -m uvicorn main:app --reload
```

Open Swagger UI at `http://127.0.0.1:8000/docs`, set `X-User-Role: data_engineer`, and upload `demand_forecasting_data.csv`.

Run ingestion:

```powershell
python ingestion.py
```

Run the Medallion transformation:

```powershell
python medallion.py
```

Run tests:

```powershell
python -m unittest -v test_medallion.py test_rbac.py
```
