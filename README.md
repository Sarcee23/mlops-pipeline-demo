# Favorita Production Demand Forecasting

This repository upgrades the earlier Azure medallion/RBAC prototype to the Corporation Favorita retail forecasting data. It preserves Bronze/Silver/Gold separation and JWT role-based access.

## Architecture

```text
data/bronze -> src/data_pipeline.py -> data/silver -> src/train.py -> artifacts/
                                                              -> src/gold_layer.py -> data/gold/
src/api.py + artifacts -> FastAPI /predict
```

- **Bronze:** immutable copies of `train.csv`, `test.csv`, `stores.csv`, `oil.csv`, `holidays_events.csv`, and other source CSVs.
- **Silver:** validated store/date/family feature grain. Transactions are deliberately excluded.
- **Gold:** test-date demand forecasts and inventory recommendations with lineage fields.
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

Training uses unique-date chronological 80/20 split. It fails and does not save a model if candidate MAE is not lower than median baseline MAE.

## Explain the model to a business audience

Training saves row-level predictions for the chronological holdout period to a compressed report artifact. Launch the interactive scorecard after training:

```powershell
streamlit run src/dashboard.py
```

Open `http://localhost:8501`. The dashboard compares actuals to forecasts, shows average error and WAPE in sales units, compares against the median baseline, highlights the largest under/over-forecast examples, and provides store/family filters. Promotion, holiday, and payday comparisons are descriptive associations, not causal claims. The Kaggle `test.csv` has no actual sales, so the accuracy report uses only the later holdout dates from `train.csv`.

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
  dcoilwtico=47.0; is_holiday=0
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/predict" `
  -Headers @{Authorization="Bearer $token"} -ContentType "application/json" -Body $body
```

Health: `GET /health` (unauthenticated).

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
