# Favorita Production Demand Forecasting

This repository upgrades the earlier Azure medallion/RBAC prototype to the Corporation Favorita retail forecasting data. It preserves Bronze/Silver/Gold separation and JWT role-based access.

## Architecture

```text
data/bronze -> src/data_pipeline.py -> data/silver -> src/train.py -> artifacts/
      |                    |                                      -> src/gold_layer.py -> data/gold/
      +---- Cosmos Bronze  +---- Cosmos Silver                               +---- Cosmos Gold
src/api.py + artifacts -> FastAPI /predict
```

- **Bronze:** immutable copies of `train.csv`, `test.csv`, `stores.csv`, `oil.csv`, `holidays_events.csv`, and other source CSVs.
- **Silver:** validated store/date/family feature grain, calendar features, and no target-date oil or transaction values. Oil is retained in Bronze but omitted from forecast features because realized future oil prices are unavailable at issuance time.
- **Gold:** test-date demand forecasts and inventory recommendations with lineage fields.
- **Cosmos DB:** optional local persistence for Bronze source rows, Silver features, and Gold forecasts. Local CSV files remain as working inputs/cache for the existing training and dashboard workflows.
- **RBAC:** JWT roles `viewer` and `admin`; optional `allowed_stores` store scope.

## Local setup

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the full pipeline

```powershell
python -m src.data_pipeline
python -m src.train
python -m src.gold_layer
```

## Persist the Favorita medallion layers in local Cosmos DB

Install and start the [Azure Cosmos DB Emulator](https://learn.microsoft.com/azure/cosmos-db/emulator). The app defaults to `http://localhost:8081/`, the local emulator key, and the `favorita_forecasting` database. If your emulator uses a different endpoint or key, set these in the same PowerShell session before running the pipeline:

```powershell
$env:COSMOS_ENDPOINT = "http://localhost:8081/"
$env:COSMOS_KEY = "<your local emulator primary key>"
$env:COSMOS_DATABASE = "favorita_forecasting"
```

Then persist the raw source files to Bronze and engineered training rows to Silver. Train as usual, then persist test-date forecasts to Gold:

```powershell
python -m src.data_pipeline --cosmos
python -m src.train
python -m src.gold_layer --cosmos
```

The emulator database contains `bronze`, `silver`, and `gold` containers. The Silver and Gold stages use deterministic IDs and upserts, so rerunning them updates matching records. The training scorecard remains backed by its local holdout report artifact; it is separate from the operational Gold forecast layer.

Training compares a recursive four-week same-weekday median baseline with a global LightGBM L1 residual model across five rolling-origin backtests. Each validation window is exactly 16 calendar days to match `test.csv`, and each model trains on the trailing 730 days to reduce the strong historical drift seen in EDA. Candidate forecasts are rolled forward without using actual sales from inside the window. Training fails and does not replace artifacts if pooled candidate MAE does not beat the seasonal baseline. Lag and rolling features use prior sales only; missing Christmas dates, which are absent for every series and marked as national holidays in the source, are restored as zero-sales closed days so daily lag positions remain accurate.

To benchmark the experimental direct Tweedie model against the current model on the same rolling folds, run `python -m src.benchmark`. This writes `artifacts/tweedie_benchmark.json` and does not replace the production model.

To compare TSB and Croston-SBA forecasts on series labeled intermittent, and inspect validation promotion-rate shifts, run `python -m src.benchmark_intermittent`. Results are written to `artifacts/intermittent_benchmark.json`; this experiment also does not replace the production model.

## Explain the model to a business audience

Training saves row-level predictions for the rolling validation windows to a compressed report artifact. Launch the interactive scorecard after training:

```powershell
streamlit run src/dashboard.py
```

Open `http://localhost:8501`. The dashboard compares actuals to forecasts, shows average, median, and 90th-percentile absolute error, WAPE, and error breakdowns by product family and demand pattern. The intermittent/regular label is based on each series' zero-sales share over the 730 days before that fold's forecast origin; validation targets do not determine the label. Use actual volume and absolute error alongside WAPE for sparse families, where a small denominator can make WAPE unstable. The dashboard also compares against a same-weekday seasonal baseline, highlights the largest under/over-forecast examples, and provides backtest-window, store, and family filters. Promotion, holiday, and payday comparisons are descriptive associations, not causal claims. The Kaggle `test.csv` has no actual sales, so forecast quality is measured on historical rolling windows from `train.csv`, not on the Kaggle test set.

## Tests and artifacts

```powershell
pytest -v --junitxml=test-results.xml
Get-Content artifacts\metrics.json
```

## Run the API

```powershell
$env:JWT_SECRET_KEY = "local-development-secret"
$env:APP_ENV = "dev"
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Mint a development token:

```powershell
Invoke-RestMethod -Method Post "http://127.0.0.1:8000/dev/token?role=viewer"
```

Send a prediction:

```powershell
$token = "<JWT>"
$body = @{
  date="2017-08-16"; store_nbr=1; family="AUTOMOTIVE"; onpromotion=0
  city="Quito"; state="Pichincha"; type="D"; cluster=13
  is_holiday=0
  sales_history=@(1..28 | ForEach-Object { 100.0 })
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/predict" `
  -Headers @{Authorization="Bearer $token"} -ContentType "application/json" -Body $body
```

`sales_history` must contain the previous 28 daily values for that store-family, oldest first and ending the day before the forecast date. For a multi-day forecast, append each prediction to the history before requesting the next date; actual sales should replace predictions when they become available. Health: `GET /health` (unauthenticated).

Gold inventory buffers use the 90th percentile under-forecast residual from rolling validation for each store-family where available. Treat this as a provisional demand buffer, not an optimized order quantity: this dataset does not contain on-hand inventory, supplier lead times, pack sizes, margin, or stockout costs.

## Docker

The image contains only source, model, metrics, and runtime dependencies. No secret is baked in.

```powershell
docker build -t favorita-forecast-api:local .
docker run --rm -d --name favorita-api -p 8000:8000 `
  -e JWT_SECRET_KEY="local-development-secret" favorita-forecast-api:local
Invoke-RestMethod "http://127.0.0.1:8000/health"
docker stop favorita-api
```

## CI failure drills

1. **Data rule:** edit or add a negative `sales` row, run `python -m src.train`, and confirm a non-zero validation failure.
2. **API:** break RBAC or remove a required Pydantic field, run `pytest tests/test_api_rbac.py -v`, and confirm the relevant 401/403/422 test fails.
3. **MAE gate:** alter the candidate to intentionally predict a poor median-like result, run `python -m src.train`, and confirm it exits without replacing `model.joblib`.
4. **Docker:** intentionally embed `JWT_SECRET_KEY` or remove `EXPOSE 8000`, run `docker build`, and confirm `test_docker_contract` or Docker validation blocks merge.
