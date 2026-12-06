import pandas as pd
from pricing_engine import compare_pricing_scenarios

# load final forecast predictions
predictions = pd.read_csv("data/final_forecast_predictions.csv")

predictions["stay_date"] = pd.to_datetime(
    predictions["stay_date"]
)

predictions = predictions[ 
    predictions["stay_date"].dt.month.between(4,8)
].copy()

predictions["random_forest_prediction"] = (
    predictions["random_forest_prediction"].clip(lower = 0)

)

# calculate historical ADR for each hotel
bookings = pd.read_csv(r"C:\Users\Archita Shrivastava\Downloads\archive (1)\hotel_bookings.csv")

bookings["total_nights"] = (
    bookings["stays_in_weekend_nights"] + bookings["stays_in_week_nights"]

)

# use completed bookings with valid ADR and stay duration
completed_bookings = bookings[ 
    (bookings["is_canceled"] == 0) &
    (bookings["adr"] > 0) &
    (bookings["total_nights"] > 0) &
    (bookings["adr"] <= 500)
].copy()

hotel_adr = (
    completed_bookings.groupby("hotel")["adr"].mean().to_dict()
)

print("\nHistorical Average ADR")

# define pricing scenarios
scenarios = [
    (0,0),
    (5,-2),
    (10,-5),
    (15, -10),
    (-5, 3),
    (-10, 6)
]

# generate pricing comparisons

all_results = []
for _, row in predictions.iterrows():
    hotel = row["hotel"]

    forecasted_demand = row["random_forest_prediction"]
    current_adr = hotel_adr[hotel]

    comparison = compare_pricing_scenarios(
        forecasted_demand = forecasted_demand, current_adr = current_adr,  scenarios = scenarios
    )

    comparison["stay_date"] = row["stay_date"]
    comparison["hotel"] = hotel
    comparison["forecasted_demand"] = forecasted_demand

    all_results.append(comparison)
# combine all results
final_results = pd.concat(
    all_results, ignore_index = True
)

# saving scenario results
final_results.to_csv(
    "data/pricing_scenario_result.csv",
    index = False
)

# aggregate revenue by hotel and scenario

summary = (
    final_results.groupby(
        ["hotel", "Price Change (%)", "Demand Change (%)"],
        as_index=False
    )
    .agg(
        Total_Estimated_Revenue=("Estimated Revenue", "sum"),
        Total_Forecasted_Demand=("forecasted_demand", "sum"),
        Total_Adjusted_Demand=("Adjusted Demand", "sum")
    )
)

summary = summary.sort_values(
    ["hotel", "Total_Estimated_Revenue"],
    ascending=[True, False]
).reset_index(drop=True)

summary.to_csv(
    "data/pricing_scenario_summary.csv",
    index=False
)

print("\nAGGREGATED HOTEL-WISE RESULTS")
print(summary.to_string(index=False))

best_scenarios = (
    summary.groupby("hotel", as_index=False)
    .head(1)
)


# display results
print("\nPricing Scenario Results")
print(best_scenarios.to_string(index=False))


print("\nAggregated Hotel Wise Results")
print(summary.to_string(index = False))

print("\nBest Scenario for each hotel")

best_scenarios = (
    summary.groupby("hotel", group_keys = False).head(1)
)

print(best_scenarios.to_string(index = False))
print("\nPricing optimization results saved sucessfully")
