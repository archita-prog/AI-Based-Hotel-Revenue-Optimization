
import pandas as pd

# Load daily demand data
df = pd.read_csv("data/daily_demand.csv")

# Convert stay_date to datetime
df["stay_date"] = pd.to_datetime(df["stay_date"])

# Sort by hotel and date
df = df.sort_values(
    ["hotel", "stay_date"]
).reset_index(drop=True)

# Calendar features
df["day_of_week"] = df["stay_date"].dt.dayofweek
df["day_of_month"] = df["stay_date"].dt.day
df["month"] = df["stay_date"].dt.month
df["year"] = df["stay_date"].dt.year
df["is_weekend"] = (
    df["day_of_week"].isin([5, 6]).astype(int)
)

# Historical demand features
for lag in [1, 7, 14, 28]:
    df[f"lag_{lag}"] = (
        df.groupby("hotel")["reservation_night_demand"]
        .shift(lag)
    )

# Rolling averages using past observations only
for window in [7, 14]:
    df[f"rolling_mean_{window}"] = (
        df.groupby("hotel")["reservation_night_demand"]
        .transform(
            lambda series: series.shift(1).rolling(window).mean()
        )
    )

# Remove rows without enough historical data
df = df.dropna().reset_index(drop=True)

# Save features
df.to_csv("data/forecasting_features.csv", index=False)

print("\nForecasting Features:")
print(df.head())

print("\nDataset Shape:", df.shape)
print("\nMissing Values:")
print(df.isnull().sum())

print("\nFeature Dataset saved successfully.")
