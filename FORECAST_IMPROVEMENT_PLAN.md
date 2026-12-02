# Forecast Improvement Implementation Plan

## Current evidence

The current model is a global LightGBM L1 residual model over a recursive
four-week same-weekday median baseline. It is evaluated over five non-overlapping
16-calendar-day rolling-origin windows and trained on the trailing 730 days.

The latest pooled backtest reports:

- MAE: 101.43 sales units per store-family-day.
- WAPE: 21.24%, compared with 23.33% for the seasonal baseline.
- Median absolute error: 6.85 units; 90th-percentile absolute error: 187.65.
- Actual sales are highly skewed: median 26 units, mean 477.51 units, and 17%
  zero-sales rows in the validation predictions.
- Error varies sharply by family. High-volume Produce has 17.2% WAPE, while
  low-volume Baby Care, Books, and Home Appliances have WAPE near 88-98%.

These metrics do not support describing the model as "78.8% accurate." A lower
WAPE is an improvement in aggregate absolute error relative to total actual
sales, but it does not mean every family is forecast well.

## Goal and provisional acceptance criteria

Improve the forecast without weakening leakage controls, the medallion data
contract, or API RBAC. Keep the 16-day operational horizon and retain the
seasonal baseline as a required comparator.

Provisional model-selection gates:

1. The candidate must beat the current model's pooled WAPE of 21.24% by at
   least 10% relatively (target WAPE at or below 19.1%) on the final
   out-of-fold comparison.
2. The candidate must beat the seasonal baseline on the aggregate score and
   on most validation windows, rather than winning through one favorable fold.
3. It must not materially worsen WAPE for priority high-volume families.
   Review sparse families with MAE, bias, and total volume as well as WAPE,
   because WAPE is unstable when actual volume is close to zero.
4. Report forecast bias and error quantiles; do not promote a model solely on
   R-squared or a claimed "accuracy percentage."

These are proposed engineering gates, not a guarantee of better results.
Business owners should eventually set family priorities and the cost of
over- versus under-forecasting.

## Implementation stages

### 1. Establish segment-level diagnostics

- Add pooled and per-family metrics: actual volume, row count, MAE, WAPE,
  mean bias, median absolute error, 90th-percentile absolute error, and
  zero-sales share.
- Add demand-density segments derived from each training cutoff only (for
  example, intermittent versus regular series), so evaluation labels never
  influence model selection.
- Show the family breakdown in the scorecard and explain that sparse-family
  WAPE can be misleading.
- Add focused tests for zero-volume families, error aggregation, and
  train-cutoff-only segmentation.

### 2. Diagnose temporal and feature effects

- Compare errors by fold, family, promotion status, holiday/payday, and demand
  density.
- Check the known promotion-rate and sales-distribution shifts between the
  training and later periods.
- Audit that every candidate uses only values available at forecast issuance.
  Do not add realized future oil prices or any other unavailable future inputs.
- If upstream data exists, assess stockouts/availability, prices and discounts,
  planned promotions, assortment changes, and store closures as potential
  predictors. Record missing signals rather than imputing them silently.

### 3. Benchmark candidate forecasting strategies

Evaluate candidates against both the current model and seasonal baseline:

- Current global LightGBM L1 residual model (control).
- A direct non-negative demand model with a Tweedie objective.
- A log-target model with an explicit inverse-transform bias correction.
- Intermittent-demand alternatives (Croston/SBA/TSB) and a two-stage
  occurrence/positive-size model for series classified as intermittent using
  training data only.
- A family or demand-density fallback to the seasonal baseline where a more
  complex method does not provide stable out-of-fold gains.

Keep the candidate set small initially. Tune only a few justified parameters
inside training folds to avoid an excessively slow search and validation
overfit.

### 4. Strengthen evaluation and select a champion

- Preserve exact 16-calendar-day recursive forecasts and cutoff-safe history.
- Add rolling origins across distinct seasonal and promotion regimes, while
  keeping a final later window untouched during candidate selection.
- Use identical folds and forecast origins for every candidate.
- Compare pooled WAPE/MAE, per-family and per-density metrics, bias, and
  high-quantile errors. Publish fold-level results.
- Select one champion only if it passes the gates above. Otherwise retain the
  current model and document which segments remain weak.

### 5. Integrate and present the selected model

- Version the model artifact and metrics together; preserve a rollback path.
- Keep the API request/RBAC contract stable unless a demonstrated feature
  requires a deliberate, documented change.
- Update the scorecard with candidate-versus-current comparisons, family
  breakdowns, and an explanation of error metrics.
- Keep inventory recommendations advisory until stock-on-hand, lead-time,
  service-level, and business-cost data are available.

## Initial implementation scope

Start with Stage 1: implement tested segment-level diagnostics and expose them
in the scorecard using the existing out-of-fold predictions. Then use that
evidence to prioritize Stage 2 and the smallest useful candidate benchmark.

## Work started and first experiment

Stage 1 is implemented: training now assigns each series an intermittent or
regular label from the 730 days before each forecast origin, and the scorecard
shows family- and demand-pattern-level MAE, WAPE, bias, zero-sales share, and
error quantiles. The current out-of-fold report was enriched with these
cutoff-safe labels without changing the saved production model.

The first Stage 3 pilot compared a direct LightGBM Tweedie model on the same
five recursive folds:

- Current model WAPE: 21.24%; Tweedie WAPE: 20.52% (3.4% relative reduction).
- Tweedie was worse on one fold (18.90% vs 15.27% WAPE) and had larger average
  underforecast bias (-21.60 vs -8.43 units).
- Tweedie improved the regular-demand segment slightly, but did not improve
  the intermittent segment.

This pilot does not pass the provisional 19.1% WAPE gate and is not promoted.
The current model remains the production champion. The benchmark is reproducible
with `python -m src.benchmark`; its results are written to
`artifacts/tweedie_benchmark.json`.
