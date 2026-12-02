from __future__ import annotations

import json

import numpy as np
import pandas as pd
import streamlit as st

from src.config import HOLDOUT_PREDICTIONS_PATH, METRICS_PATH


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
    if selected_family != "All families":
        view = view[view["family"] == selected_family]
    if selected_store != "All stores":
        view = view[view["store_nbr"] == int(selected_store)]
    if view.empty:
        st.warning("No validation rows match these filters.")
        st.stop()

    actual = view["actual_sales"]
    predicted = view["predicted_sales"]
    candidate_mae = float(view["absolute_error"].mean())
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
        f"Validation period: {start_date:%d %b %Y} to {end_date:%d %b %Y} "
        f"| Rows shown: {len(view):,} store-family-days"
    )

    cards = st.columns(5)
    cards[0].metric(
        "Typical miss (MAE)",
        f"{candidate_mae:,.1f} units",
        delta=f"{abs(improvement):.1f}% {improvement_direction} than simple baseline",
    )
    cards[1].metric(
        "Total miss vs. actual sales (WAPE)",
        f"{wape:.1%}" if wape is not None else "N/A",
    )
    cards[2].metric(
        "Average forecast bias",
        f"{bias:+,.1f} units",
        help="Positive means the model forecasts high on average; negative means it forecasts low.",
    )
    cards[3].metric(
        f"Within +/- {tolerance:,} units",
        f"{close_share:.1f}%",
    )
    cards[4].metric(
        "Explained variation (R2)",
        f"{float(metrics['candidate_r2']):.3f}",
        help="Overall holdout R2. Closer to 1 indicates better fit; this is not an accuracy percentage.",
    )

    with st.expander("How to read these numbers"):
        st.markdown(
            "- **MAE:** average size of the miss for one store, product family, and day. "
            "Lower is better.\n"
            "- **WAPE:** total absolute error divided by total actual sales. "
            "For example, 20% means total misses add up to about one-fifth of actual sales.\n"
            "- **Bias:** whether forecasts tend to run high or low. Near zero is preferable.\n"
            "- **Baseline:** a simple median-only forecast; beating it is a useful check, "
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
