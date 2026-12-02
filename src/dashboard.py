from __future__ import annotations

import json

import numpy as np
import pandas as pd
import streamlit as st

from src.config import HOLDOUT_PREDICTIONS_PATH, METRICS_PATH
from src.evaluation import summarize_forecast_groups


@st.cache_data(show_spinner="Loading the time-based holdout results...")
def load_report_data() -> tuple[pd.DataFrame, dict[str, object]]:
    if not HOLDOUT_PREDICTIONS_PATH.is_file() or not METRICS_PATH.is_file():
        raise FileNotFoundError(
            "Report artifacts are missing. Run `python -m src.train` first."
        )
    predictions = pd.read_csv(
        HOLDOUT_PREDICTIONS_PATH,
        parse_dates=["date"],
    )
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return predictions, metrics


def main() -> None:
    st.set_page_config(page_title="Demand Forecast Scorecard", layout="wide")
    st.title("Demand forecast: how close are we?")
    st.write(
        "This scorecard checks predictions against real sales from a later, "
        "held-out time period that the model did not train on."
    )

    try:
        predictions, metrics = load_report_data()
    except (FileNotFoundError, json.JSONDecodeError, KeyError, ValueError) as error:
        st.error(str(error))
        st.stop()

    sidebar = st.sidebar
    sidebar.header("Explore the results")
    fold_options = ["All validation windows"] + [
        str(value) for value in sorted(predictions["validation_fold"].unique())
    ]
    selected_fold = sidebar.selectbox("Backtest window", fold_options)
    family_options = ["All families"] + sorted(predictions["family"].unique().tolist())
    selected_family = sidebar.selectbox("Product family", family_options)
    store_options = ["All stores"] + [
        str(value) for value in sorted(predictions["store_nbr"].unique())
    ]
    selected_store = sidebar.selectbox("Store", store_options)
    tolerance = sidebar.slider(
        "What counts as a close forecast? (sales units)",
        min_value=0,
        max_value=2000,
        value=100,
        step=50,
    )

    view = predictions
    if selected_fold != "All validation windows":
        view = view[view["validation_fold"] == int(selected_fold)]
    if selected_family != "All families":
        view = view[view["family"] == selected_family]
    if selected_store != "All stores":
        view = view[view["store_nbr"] == int(selected_store)]
    if view.empty:
        st.warning("No validation rows match these filters.")
        st.stop()

    actual = view["actual_sales"]
    candidate_mae = float(view["absolute_error"].mean())
    median_absolute_error = float(view["absolute_error"].median())
    p90_absolute_error = float(view["absolute_error"].quantile(0.90))
    baseline_mae = float((actual - view["baseline_prediction"]).abs().mean())
    total_actual = float(actual.sum())
    wape = float(view["absolute_error"].sum() / total_actual) if total_actual > 0 else None
    bias = float(view["forecast_error"].mean())
    improvement = (
        (baseline_mae - candidate_mae) / baseline_mae * 100
        if baseline_mae > 0
        else 0.0
    )
    improvement_direction = "lower" if improvement >= 0 else "higher"
    close_share = float((view["absolute_error"] <= tolerance).mean() * 100)

    start_date = pd.Timestamp(metrics["test_date_min"]).date()
    end_date = pd.Timestamp(metrics["test_date_max"]).date()
    st.caption(
        f"{metrics['validation_method']} | Backtest dates span "
        f"{start_date:%d %b %Y} to {end_date:%d %b %Y} "
        f"| Rows shown: {len(view):,} store-family-days"
    )

    cards = st.columns(6)
    cards[0].metric(
        "Average miss (MAE)",
        f"{candidate_mae:,.1f} units",
        delta=f"{abs(improvement):.1f}% {improvement_direction} than simple baseline",
    )
    cards[1].metric(
        "Median absolute miss",
        f"{median_absolute_error:,.1f} units",
    )
    cards[2].metric(
        "90th-percentile miss",
        f"{p90_absolute_error:,.1f} units",
        help="90% of forecast errors are at or below this size.",
    )
    cards[3].metric(
        "Total miss vs. actual sales (WAPE)",
        f"{wape:.1%}" if wape is not None else "N/A",
    )
    cards[4].metric(
        "Average forecast bias",
        f"{bias:+,.1f} units",
        help="Positive means the model forecasts high on average; negative means it forecasts low.",
    )
    cards[5].metric(
        f"Within +/- {tolerance:,} units",
        f"{close_share:.1f}%",
    )
    st.caption(
        f"Overall R²: {float(metrics['candidate_r2']):.3f}. "
        "R² is not an accuracy percentage."
    )

    st.subheader("Error by product family")
    st.caption(
        "These values follow the current sidebar filters. WAPE can look extreme "
        "for families with very little actual sales; compare it with actual volume and MAE."
    )
    family_summary = summarize_forecast_groups(view, ["family"])
    family_summary["wape_percent"] = family_summary["wape"].astype(float) * 100
    family_summary["zero_sales_share_percent"] = (
        family_summary["zero_sales_share"] * 100
    )
    family_summary = family_summary.sort_values(
        "wape_percent",
        ascending=False,
        na_position="last",
    ).rename(columns={
        "family": "Product family",
        "row_count": "Store-family-days",
        "actual_sales": "Actual sales units",
        "mae": "MAE (units)",
        "wape_percent": "WAPE (%)",
        "mean_bias": "Mean bias (units)",
        "median_absolute_error": "Median miss (units)",
        "p90_absolute_error": "90th-percentile miss (units)",
        "zero_sales_share_percent": "Zero-sales rows (%)",
    })
    family_columns = [
        "Product family",
        "Store-family-days",
        "Actual sales units",
        "WAPE (%)",
        "MAE (units)",
        "Median miss (units)",
        "90th-percentile miss (units)",
        "Mean bias (units)",
        "Zero-sales rows (%)",
    ]
    st.dataframe(
        family_summary[family_columns].round(1),
        hide_index=True,
        use_container_width=True,
    )

    if "demand_density_segment" in view.columns:
        st.subheader("Error by demand pattern")
        st.caption(
            "Each series is classified using its zero-sales share in the 730 days "
            "before that fold's forecast origin; validation sales are not used to assign the segment."
        )
        density_summary = summarize_forecast_groups(
            view,
            ["demand_density_segment"],
        )
        density_summary["wape_percent"] = density_summary["wape"].astype(float) * 100
        density_summary["zero_sales_share_percent"] = (
            density_summary["zero_sales_share"] * 100
        )
        density_summary = density_summary.rename(columns={
            "demand_density_segment": "Demand pattern",
            "row_count": "Store-family-days",
            "actual_sales": "Actual sales units",
            "mae": "MAE (units)",
            "wape_percent": "WAPE (%)",
            "mean_bias": "Mean bias (units)",
            "median_absolute_error": "Median miss (units)",
            "p90_absolute_error": "90th-percentile miss (units)",
            "zero_sales_share_percent": "Zero-sales rows (%)",
        })
        density_columns = [
            "Demand pattern",
            "Store-family-days",
            "Actual sales units",
            "WAPE (%)",
            "MAE (units)",
            "Median miss (units)",
            "90th-percentile miss (units)",
            "Mean bias (units)",
            "Zero-sales rows (%)",
        ]
        st.dataframe(
            density_summary[density_columns].round(1),
            hide_index=True,
            use_container_width=True,
        )

    st.subheader("Error by promotion status")
    st.caption(
        "Promotion status comes from the promotion count in each forecast row. "
        "These error differences are descriptive, not proof that promotion caused a miss."
    )
    promotion_view = view.assign(
        promotion_status=np.where(
            view["onpromotion"] > 0,
            "promotion",
            "no_promotion",
        )
    )
    promotion_summary = summarize_forecast_groups(
        promotion_view,
        ["promotion_status"],
    )
    promotion_summary["wape_percent"] = (
        promotion_summary["wape"].astype(float) * 100
    )
    promotion_summary = promotion_summary.rename(columns={
        "promotion_status": "Promotion status",
        "row_count": "Store-family-days",
        "actual_sales": "Actual sales units",
        "wape_percent": "WAPE (%)",
        "mae": "MAE (units)",
        "mean_bias": "Mean bias (units)",
        "median_absolute_error": "Median miss (units)",
        "p90_absolute_error": "90th-percentile miss (units)",
        "zero_sales_share": "Zero-sales share",
    })
    promotion_columns = [
        "Promotion status",
        "Store-family-days",
        "Actual sales units",
        "WAPE (%)",
        "MAE (units)",
        "Median miss (units)",
        "90th-percentile miss (units)",
        "Mean bias (units)",
    ]
    st.dataframe(
        promotion_summary[promotion_columns].round(1),
        hide_index=True,
        use_container_width=True,
    )

    with st.expander("How to read these numbers"):
        st.markdown(
            "- **MAE:** average size of the miss for one store, product family, and day. "
            "Large outliers can make it much higher than the median miss.\n"
            "- **Median and 90th-percentile miss:** the median is the midpoint error; "
            "the 90th percentile shows a larger-error case.\n"
            "- **WAPE:** total absolute error divided by total actual sales. "
            "For example, 20% means total misses add up to about one-fifth of actual sales.\n"
            "- WAPE is unstable for families with very little actual sales. Check actual "
            "volume and MAE alongside it.\n"
            "- **Bias:** whether forecasts tend to run high or low. Near zero is preferable.\n"
            "- **R²:** explained variation, not an accuracy percentage.\n"
            "- **Baseline:** the median sales from the same weekday in the prior four weeks; "
            "beating it is a useful check, "
            "not proof that the model is ready for every operational decision.\n"
            "- These are sales units, not dollars. No inventory, margin, or stockout costs "
            "are included."
        )

    st.subheader("Actual sales vs. forecast over time")
    daily = (
        view.groupby("date")[["actual_sales", "predicted_sales"]]
        .sum()
        .rename(columns={
            "actual_sales": "Actual sales",
            "predicted_sales": "Model forecast",
        })
        .asfreq("D")
        .reset_index()
    )
    st.line_chart(
        daily,
        x="date",
        y=["Actual sales", "Model forecast"],
        x_label="Date",
        y_label="Sales units",
    )
    st.caption(
        "Each line sums the selected store/family forecasts and actual sales by day. "
        "The model was evaluated on this later period, not trained on it."
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Where were the largest misses?")
        under = view.nsmallest(8, "forecast_error")[
            ["date", "store_nbr", "family", "actual_sales", "predicted_sales", "forecast_error"]
        ].copy()
        under = under.rename(columns={"forecast_error": "Forecast minus actual"})
        st.markdown("**Largest under-forecasts** — review these for possible missed demand.")
        st.dataframe(under, hide_index=True, use_container_width=True)
    with right:
        over = view.nlargest(8, "forecast_error")[
            ["date", "store_nbr", "family", "actual_sales", "predicted_sales", "forecast_error"]
        ].copy()
        over = over.rename(columns={"forecast_error": "Forecast minus actual"})
        st.markdown("**Largest over-forecasts** — review these for possible excess planning.")
        st.dataframe(over, hide_index=True, use_container_width=True)

    st.subheader("Business signals to investigate")
    st.caption(
        "These are descriptive patterns in the validation data, not proof that an event "
        "caused higher sales. Compare them with promotion cost, stock, and margin before acting."
    )
    signal_columns = st.columns(3)
    comparisons = [
        ("Promotion days", view["onpromotion"] > 0),
        ("Holiday days", view["is_holiday"] == 1),
        ("Payday dates", view["is_payday"] == 1),
    ]
    for column, (label, event_mask) in zip(signal_columns, comparisons):
        event_mean = float(actual[event_mask].mean()) if event_mask.any() else None
        ordinary_mask = ~event_mask
        ordinary_mean = float(actual[ordinary_mask].mean()) if ordinary_mask.any() else None
        if event_mean is None or ordinary_mean is None or ordinary_mean == 0:
            column.info(f"{label}: not enough comparable rows in this selection.")
            continue
        difference_pct = (event_mean / ordinary_mean - 1) * 100
        direction = "higher" if difference_pct >= 0 else "lower"
        column.metric(
            f"Average sales on {label.lower()}",
            f"{event_mean:,.1f} units",
            delta=f"{abs(difference_pct):.1f}% {direction} than other days",
        )

    st.info(
        "Practical next step: use the largest under- and over-forecast examples to "
        "prioritize a store/family review. This validation report alone should not be "
        "treated as an automatic replenishment order."
    )


if __name__ == "__main__":
    main()
