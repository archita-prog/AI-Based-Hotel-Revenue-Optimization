import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

results = pd.read_csv("data/forecast_predictions.csv")
results["stay_date"] = pd.to_datetime(results["stay_date"])

#calculate prediction erors
results["error"] = (
    results["reservation_night_demand"] - results["random_forest_prediction"]

)
results["absolute_error"] = (results["error"]).abs()

#overall error by hotel
hotel_errors = (
    results.groupby("hotel").agg(
        MAE = ("absolute_error", "mean"), 
        Actual_Demand = ("reservation_night_demand", "sum"),
        Total_Error = ("absolute_error", "sum")
    )
)

hotel_errors["WAPE"] = (hotel_errors["Total_Error"] / hotel_errors["Actual_Demand"]) * 100
print("\nError by hotel:")
print(hotel_errors.round(2))

plt.figure(figsize=(14, 6))

for hotel in results["hotel"].unique():
    hotel_data = results[results["hotel"] == hotel]

    plt.plot(
        hotel_data["stay_date"],
        hotel_data["reservation_night_demand"],
        label = f"{hotel} Actual"
    )
    plt.plot(
        hotel_data["stay_date"],
        hotel_data["random_forest_prediction"],
        label = f"{hotel} Predicted",
        linestyle = "--"
    )
plt.title("Actual vs Predicted Daily Demand")
plt.xlabel("Stay Date")
plt.ylabel("Reservation-Night Demand")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Error distribution
plt.figure(figsize=(10, 5))
sns.histplot(results["error"], bins=30, kde=True)
plt.title("Distribution of Forecast Errors")
plt.xlabel("Actual Demand - Predicted Demand")
plt.tight_layout()
plt.show()

# Highest prediction errors
print("\nTop 10 Largest Prediction Errors:")
print(
    results.nlargest(10, "absolute_error")[
        [
            "stay_date",
            "hotel",
            "reservation_night_demand",
            "random_forest_prediction",
            "error"
        ]
    ].to_string(index=False)
)


# Investigate September 2017 predictions
september = results[
    results["stay_date"].dt.month == 9
].copy()

print("\nSeptember 2017 Prediction Analysis:")

print(
    september.groupby("hotel")[
        [
            "reservation_night_demand",
            "random_forest_prediction",
            "error"
        ]
    ].mean().round(2)
)

# Compare actual and predicted demand by date
plt.figure(figsize=(14, 6))

sns.lineplot(
    data=september,
    x="stay_date",
    y="reservation_night_demand",
    hue="hotel",
    marker="o"
)

sns.lineplot(
    data=september,
    x="stay_date",
    y="random_forest_prediction",
    hue="hotel",
    linestyle="--"
)

plt.title("September 2017: Actual vs Predicted Demand")
plt.xlabel("Date")
plt.ylabel("Reservation-Night Demand")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Compare prediction errors by month
results["month"] = results["stay_date"].dt.month

monthly_errors = (
    results.groupby("month")
    .apply(
        lambda group: (
            group["error"].abs().sum()
            / group["reservation_night_demand"].sum()
        ) * 100,
        include_groups=False
    )
)

print("\nWAPE by Calendar Month:")
print(monthly_errors.round(2))


# Evaluate only complete months: April to August 2017
complete_test = results[
    results["stay_date"] < "2017-09-01"
].copy()

actual = complete_test["reservation_night_demand"]
predicted = complete_test["random_forest_prediction"]

mae = (actual - predicted).abs().mean()

rmse = np.sqrt(
    ((actual - predicted) ** 2).mean()
)

wape = (
    (actual - predicted).abs().sum()
    / actual.abs().sum()
) * 100

print("\nFINAL EVALUATION - APRIL TO AUGUST 2017")
print("Test rows:", len(complete_test))
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("WAPE:", round(wape, 2), "%")

# Hotel-wise evaluation for complete months
for hotel, group in complete_test.groupby("hotel"):
    hotel_wape = (
        group["error"].abs().sum()
        / group["reservation_night_demand"].sum()
    ) * 100

    print(f"{hotel} WAPE: {hotel_wape:.2f}%")


# Compare both models on exactly the same test dates

for name, column in [
    ("Weekly Seasonal Baseline", "baseline_prediction"),
    ("Random Forest", "random_forest_prediction")
]:
    actual = complete_test["reservation_night_demand"]
    predicted = complete_test[column]

    mae = (actual - predicted).abs().mean()

    rmse = np.sqrt(
        ((actual - predicted) ** 2).mean()
    )

    wape = (
        (actual - predicted).abs().sum()
        / actual.sum()
    ) * 100

    print(f"\n{name} - April to August")
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("WAPE:", round(wape, 2), "%")




