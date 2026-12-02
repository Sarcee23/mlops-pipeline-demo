# Role-Based Access Control

The pipeline has three application roles for least-privilege access to uploads and the Cosmos DB medallion layers.

| Role | Upload | Bronze | Silver | Gold |
|---|---|---|---|---|
| Data Engineer | Create/read/write | Read/write | Read/write | Read/write |
| Data Analyst | No | No | Read | Read |
| ML Engineer | No | No | No | Read |

## Data Engineer

- Uploads CSV files.
- Runs ingestion and the medallion transformation.
- Can inspect all three layers for troubleshooting and reprocessing.

## Data Analyst

- Consumes standardized data.
- Reads Silver and Gold records.
- Cannot upload or modify pipeline data.

## ML Engineer

- Reads only the business-ready and ML-ready Gold layer.
- Cannot access raw or intermediate records or upload new files.

## API behavior

Send a role in the `X-User-Role` header:

```text
X-User-Role: data_engineer
X-User-Role: data_analyst
X-User-Role: ml_engineer
```

- `POST /upload` requires `data_engineer`.
- `GET /roles` lists the role policy.
- `GET /access-check?action=read&layer=gold` checks a role permission.

This header models RBAC for the local assignment. In Azure production, use authenticated Entra ID JWT role claims or Managed Identity plus Azure RBAC. A caller-controlled header should not be the final security boundary.
