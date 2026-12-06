
import pandas as pd
import numpy as np

from sklearn.model_selection import TimeSeriesSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    ExtraTreesRegressor
)
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load data
df = pd.read_csv("data/forecasting_features.csv")
df["stay_date"] = pd.to_datetime(df["stay_date"])

df = df.sort_values(
    ["stay_date", "hotel"]
).reset_index(drop=True)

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

# Keep the final test period untouched
unique_dates = np.array(sorted(df["stay_date"].unique()))

split_position = int(len(unique_dates) * 0.80)
split_date = unique_dates[split_position]

train = df[df["stay_date"] < split_date].copy()

print("Model comparison training period:")
print(train["stay_date"].min(), "to", train["stay_date"].max())

# Models to compare
models = {
    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=2,
        loss="huber",
        random_state=42
    ),

    "Extra Trees": ExtraTreesRegressor(
        n_estimators=300,
        min_samples_leaf=3,
        max_features=0.8,
        random_state=42,
        n_jobs=-1
    )
}

# Preprocess hotel category
preprocessor = ColumnTransformer(
    transformers=[
        (
            "hotel",
            OneHotEncoder(handle_unknown="ignore"),
            ["hotel"]
        )
    ],
    remainder="passthrough"
)

# Chronological validation
training_dates = np.array(sorted(train["stay_date"].unique()))

time_split = TimeSeriesSplit(n_splits=4)

results = []

for fold, (train_idx, val_idx) in enumerate(
    time_split.split(training_dates), start=1
):

    fold_train_dates = training_dates[train_idx]
    fold_val_dates = training_dates[val_idx]

    fold_train = train[
        train["stay_date"].isin(fold_train_dates)
    ]

    fold_val = train[
        train["stay_date"].isin(fold_val_dates)
    ]

    X_train = fold_train[features]
    y_train = fold_train[target]

    X_val = fold_val[features]
    y_val = fold_val[target]

    # Seasonal baseline
    baseline_predictions = fold_val["lag_7"]

    baseline_mae = mean_absolute_error(
        y_val, baseline_predictions
    )

    baseline_rmse = np.sqrt(
        mean_squared_error(y_val, baseline_predictions)
    )

    baseline_wape = (
        np.abs(y_val - baseline_predictions).sum()
        / np.abs(y_val).sum()
    ) * 100

    results.append({
        "Model": "Weekly Baseline",
        "Fold": fold,
        "MAE": baseline_mae,
        "RMSE": baseline_rmse,
        "WAPE": baseline_wape
    })

    # Train and evaluate each ML model
    for name, regressor in models.items():

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("regressor", regressor)
            ]
        )

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_val)

        mae = mean_absolute_error(y_val, predictions)

        rmse = np.sqrt(
            mean_squared_error(y_val, predictions)
        )

        wape = (
            np.abs(y_val - predictions).sum()
            / np.abs(y_val).sum()
        ) * 100

        results.append({
            "Model": name,
            "Fold": fold,
            "MAE": mae,
            "RMSE": rmse,
            "WAPE": wape
        })

        print(
            f"Completed Fold {fold}: {name}"
        )

# Display fold-wise results
results_df = pd.DataFrame(results)

print("\nFOLD-WISE RESULTS")
print(
    results_df.round(2).to_string(index=False)
)

# Average performance across folds
summary = (
    results_df.groupby("Model")
    .agg(
        Mean_MAE=("MAE", "mean"),
        Mean_RMSE=("RMSE", "mean"),
        Mean_WAPE=("WAPE", "mean"),
        WAPE_Std=("WAPE", "std")
    )
    .sort_values("Mean_WAPE")
)

print("\nMODEL COMPARISON SUMMARY")
print(summary.round(2))

# Save results
results_df.to_csv(
    "data/model_comparison_results.csv",
    index=False
)

summary.to_csv(
    "data/model_comparison_summary.csv"
)

print("\nComparison results saved successfully.")
