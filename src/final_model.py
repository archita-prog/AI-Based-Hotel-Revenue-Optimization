
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load data
df = pd.read_csv("data/forecasting_features.csv")
df["stay_date"] = pd.to_datetime(df["stay_date"])

df = df.sort_values(["stay_date", "hotel"]).reset_index(drop=True)

# Target and features
target = "reservation_night_demand"

features = [
    "hotel",
    "day_of_week",
    "day_of_month",
    "month",
    "year",
    "is_weekend",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_14"
]

# Chronological train-test split
unique_dates = np.array(sorted(df["stay_date"].unique()))

split_position = int(len(unique_dates) * 0.80)
split_date = unique_dates[split_position]

train = df[df["stay_date"] < split_date].copy()
test = df[df["stay_date"] >= split_date].copy()

X_train = train[features]
y_train = train[target]

X_test = test[features]
y_test = test[target]

print("Training period:", train["stay_date"].min(), "to", train["stay_date"].max())
print("Testing period:", test["stay_date"].min(), "to", test["stay_date"].max())

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("hotel", OneHotEncoder(handle_unknown="ignore"), ["hotel"])
    ],
    remainder="passthrough"
)

# Selected model
model = RandomForestRegressor(
    n_estimators=300,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1
)

# Complete pipeline
from sklearn.pipeline import Pipeline

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])

# Train
pipeline.fit(X_train, y_train)

# Predict
test["random_forest_prediction"] = pipeline.predict(X_test)

# Evaluate
y_pred = test["random_forest_prediction"]

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
wape = (
    np.abs(y_test - y_pred).sum()
    / np.abs(y_test).sum()
) * 100

# Weekly baseline
baseline_predictions = test["lag_7"]

baseline_mae = mean_absolute_error(y_test, baseline_predictions)
baseline_rmse = np.sqrt(mean_squared_error(y_test, baseline_predictions))
baseline_wape = (
    np.abs(y_test - baseline_predictions).sum()
    / np.abs(y_test).sum()
) * 100

print("\nRANDOM FOREST RESULTS")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("WAPE:", round(wape, 2), "%")

print("\nWEEKLY BASELINE RESULTS")
print("MAE:", round(baseline_mae, 2))
print("RMSE:", round(baseline_rmse, 2))
print("WAPE:", round(baseline_wape, 2), "%")

# Save predictions
test.to_csv("data/final_forecast_predictions.csv", index=False)

# Save trained model
os.makedirs("models", exist_ok=True)

joblib.dump(pipeline, "models/random_forest_demand_model.pkl")

print("\nModel and predictions saved successfully.")
