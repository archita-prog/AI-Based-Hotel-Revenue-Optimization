
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
# PAGE CONFIGURATION

st.set_page_config(
    page_title="RevenueIQ | Hotel Revenue Optimization",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
# LOAD DATA

@st.cache_data
def load_data():
    predictions = pd.read_csv(
        DATA_DIR / "final_forecast_predictions.csv"
    )

    pricing = pd.read_csv(
        DATA_DIR / "pricing_scenario_result.csv"
    )

    summary = pd.read_csv(
        DATA_DIR / "pricing_scenario_summary.csv"
    )

    model_comparison = pd.read_csv(
        DATA_DIR / "model_comparison_summary.csv",
        index_col=0
    )

    predictions["stay_date"] = pd.to_datetime(
        predictions["stay_date"]
    )

    pricing["stay_date"] = pd.to_datetime(
        pricing["stay_date"]
    )

    return predictions, pricing, summary, model_comparison


try:
    predictions, pricing, summary, model_comparison = load_data()

except FileNotFoundError as error:
    st.error(f"Required data file not found: {error}")
    st.stop()

# HEADER
st.title("RevenueIQ")

st.markdown(
    "### Intelligent Hotel Revenue Optimization Platform"
)

st.caption(
    "Demand Forecasting | Pricing Scenarios | Revenue Analytics"
)

st.divider()

# SIDEBAR: HOTEL SELECTION
st.sidebar.title("Dashboard Controls")

hotels = sorted(predictions["hotel"].unique())

selected_hotel = st.sidebar.selectbox(
    "Select Hotel",
    hotels
)

# FILTER DATA


hotel_predictions = predictions[
    predictions["hotel"] == selected_hotel
].copy()

hotel_pricing = pricing[
    pricing["hotel"] == selected_hotel
].copy()

hotel_summary = summary[
    summary["hotel"] == selected_hotel
].copy()

# Primary evaluation period: April-August 2017
hotel_predictions = hotel_predictions[
    hotel_predictions["stay_date"].dt.month.between(4, 8)
]

hotel_pricing = hotel_pricing[
    hotel_pricing["stay_date"].dt.month.between(4, 8)
]

if hotel_predictions.empty or hotel_pricing.empty or hotel_summary.empty:
    st.error("No data available for the selected hotel.")
    st.stop()

# BASELINE AND BEST SCENARIO

baseline_rows = hotel_pricing[
    hotel_pricing["Price Change (%)"] == 0
]

current_summary = hotel_summary[
    hotel_summary["Price Change (%)"] == 0
]

if baseline_rows.empty or current_summary.empty:
    st.error("Baseline pricing scenario is missing.")
    st.stop()

base_adr = baseline_rows["Proposed ADR"].iloc[0]

current_scenario = current_summary.iloc[0]

best_scenario = hotel_summary.sort_values(
    "Total_Estimated_Revenue",
    ascending=False
).iloc[0]

forecasted_demand = hotel_predictions[
    "random_forest_prediction"
].clip(lower=0).sum()

baseline_revenue = current_scenario[
    "Total_Estimated_Revenue"
]

best_scenario_revenue = best_scenario[
    "Total_Estimated_Revenue"
]

recommendation_improvement = (
    (best_scenario_revenue - baseline_revenue)
    / baseline_revenue * 100
    if baseline_revenue > 0 else 0
)

# INTERACTIVE PRICING INPUTS
st.sidebar.divider()

st.sidebar.subheader("Test Your Own Pricing Scenario")

price_change = st.sidebar.slider(
    "Price Change (%)",
    min_value=-20,
    max_value=30,
    value=10,
    step=1
)

demand_change = st.sidebar.slider(
    "Assumed Demand Change (%)",
    min_value=-30,
    max_value=20,
    value=-5,
    step=1
)

# CUSTOM SCENARIO CALCULATION

proposed_adr = base_adr * (
    1 + price_change / 100
)

adjusted_demand = forecasted_demand * (
    1 + demand_change / 100
)

custom_current_revenue = base_adr * forecasted_demand

custom_revenue = proposed_adr * adjusted_demand

custom_revenue_difference = (
    custom_revenue - custom_current_revenue
)

custom_revenue_change = (
    custom_revenue_difference / custom_current_revenue * 100
    if custom_current_revenue > 0 else 0
)

# MAIN KPI SECTION

st.subheader("📊 Revenue Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Forecasted Reservation-Nights",
    f"{forecasted_demand:,.0f}"
)

col2.metric(
    "Current Scenario Revenue",
    f"€{baseline_revenue:,.0f}"
)

col3.metric(
    "Best Tested Scenario Revenue",
    f"€{best_scenario_revenue:,.0f}"
)

col4.metric(
    "Estimated Revenue Improvement",
    f"{recommendation_improvement:.2f}%",
    delta=f"{recommendation_improvement:.2f}%"
)

# CUSTOM PRICING RESULTS
st.divider()

st.subheader("Your Custom Pricing Scenario")

st.caption(
    f"Testing a {price_change:+d}% price change "
    f"and an assumed {demand_change:+d}% demand change."
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Proposed ADR",
    f"€{proposed_adr:,.2f}"
)

col2.metric(
    "Adjusted Demand",
    f"{adjusted_demand:,.0f}"
)

col3.metric(
    "Estimated Revenue",
    f"€{custom_revenue:,.0f}",
    delta=f"€{custom_revenue_difference:,.0f}"
)

col4.metric(
    "Revenue Change",
    f"{custom_revenue_change:.2f}%",
    delta=f"{custom_revenue_change:.2f}%"
)

custom_comparison = pd.DataFrame({
    "Scenario": ["Current", "Your Custom Scenario"],
    "Estimated Revenue": [
        custom_current_revenue,
        custom_revenue
    ]
})

fig_custom = px.bar(
    custom_comparison,
    x="Scenario",
    y="Estimated Revenue",
    title="Current vs Custom Pricing Scenario",
    text_auto=".2s"
)

st.plotly_chart(
    fig_custom,
    use_container_width=True
)

st.info(
    "Demand response is a user-defined assumption, "
    "not a learned price elasticity estimate."
)

# DEMAND FORECAST
st.divider()

st.subheader("Demand Forecast")

fig_forecast = go.Figure()

fig_forecast.add_trace(
    go.Scatter(
        x=hotel_predictions["stay_date"],
        y=hotel_predictions["reservation_night_demand"],
        mode="lines",
        name="Actual Demand"
    )
)

fig_forecast.add_trace(
    go.Scatter(
        x=hotel_predictions["stay_date"],
        y=hotel_predictions["random_forest_prediction"],
        mode="lines",
        name="Predicted Demand"
    )
)

fig_forecast.update_layout(
    xaxis_title="Stay Date",
    yaxis_title="Reservation-Night Demand",
    hovermode="x unified",
    height=420
)

st.plotly_chart(
    fig_forecast,
    use_container_width=True
)

# MODEL PERFORMANCE

st.divider()

st.subheader("Model Performance Comparison")

model_display = model_comparison.reset_index()

# Ensure the model-name column has a consistent name
model_display = model_display.rename(
    columns={model_display.columns[0]: "Model"}
)

fig_models = px.bar(
    model_display,
    x="Model",
    y="Mean_WAPE",
    title="Cross-Validation WAPE Comparison",
    text="Mean_WAPE"
)

fig_models.update_layout(
    yaxis_title="Mean WAPE (%)",
    xaxis_title="Model",
    height=380
)

st.plotly_chart(
    fig_models,
    use_container_width=True
)

st.dataframe(
    model_display,
    use_container_width=True,
    hide_index=True
)

# PRICING SCENARIO ANALYSIS
st.divider()
st.subheader("Pricing Scenario Analysis")

fig_pricing = px.bar(
    hotel_summary,
    x="Price Change (%)",
    y="Total_Estimated_Revenue",
    color="Price Change (%)",
    text="Total_Estimated_Revenue",
    title="Estimated Revenue Under Tested Pricing Scenarios"
)

fig_pricing.update_layout(
    xaxis_title="Price Change (%)",
    yaxis_title="Estimated Revenue (€)",
    showlegend=False,
    height=420
)

st.plotly_chart(
    fig_pricing,
    use_container_width=True
)

# BEST PRICING RECOMMENDATION
st.divider()

st.subheader("Recommended Pricing Scenario")

rec1, rec2, rec3 = st.columns(3)

rec1.metric(
    "Recommended Price Change",
    f"{best_scenario['Price Change (%)']:+.0f}%"
)

rec2.metric(
    "Assumed Demand Change",
    f"{best_scenario['Demand Change (%)']:+.0f}%"
)

rec3.metric(
    "Estimated Revenue",
    f"€{best_scenario_revenue:,.0f}"
)

st.info(
    "This is the highest-revenue scenario among the "
    "assumptions tested. Demand responses are user-defined, "
    "not learned price elasticity estimates."
)

# DETAILED PRICING RESULTS

st.divider()

st.subheader("Detailed Pricing Scenario Results")

st.dataframe(
    hotel_summary.sort_values(
        "Total_Estimated_Revenue",
        ascending=False
    ),
    use_container_width=True,
    hide_index=True
)

# FOOTER
st.divider()

st.caption(
    "RevenueIQ | Hotel Revenue Optimization Prototype | "
    "Forecast evaluation period: April-August 2017 | "
    "Revenue figures are estimates, not audited financial results."
)
