import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_squared_error

df = pd.read_csv("data/forecasting_features.csv")

df["stay_date"] = pd.to_datetime(df["stay_date"])
df = df.sort_values(["stay_date", "hotel"]).reset_index(drop = True)

unique_dates = sorted(df["stay_date"].unique())
split_position = int(len(unique_dates) * 0.80)
split_date = unique_dates[split_position]

train = df[df["stay_date"] < split_date].copy()
test = df[df["stay_date"] >= split_date].copy()

print("Training period:")
print(train["stay_date"].min(), "to", train["stay_date"].max())

print("Testing period:")
print(test["stay_date"].min(), "to", test["stay_date"].max())

print("\nTraining rows:", len(train))
print("Testing rows:", len(test))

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

X_train = train[features]
X_test = test[features]

y_train = train[target]
y_test = test[target]

baseline_predictions = test["lag_7"]

preprocessor = ColumnTransformer(
    transformers=[
        ("hotel", OneHotEncoder(handle_unknown="ignore"), ["hotel"])
    ],
    remainder="passthrough"
)

#build model
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(n_estimators=200, min_samples_leaf = 3, random_state=42, n_jobs=-1))
    ]
)

model.fit(X_train, y_train)
predictions = model.predict(X_test)

#evaluation fuction
def evaluate_model(actual, predicted, model_name):
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    
    wape = (
        np.abs(actual - predicted).sum() / np.abs(actual).sum()

    ) * 100

    print(f"\n{model_name}")
    print("MAE:", round(mae, 2))
    print("RMSE", round(rmse, 2))
    print("WAPE", round(wape, 2), "%")

evaluate_model(y_test, baseline_predictions, "Weekly Seasonal Baseline")

evaluate_model(y_test, predictions, "Random Forest")


from sklearn.model_selection import TimeSeriesSplit
from sklearn.base import clone

# Walk-forward validation on training data only
training_dates = np.array(sorted(train["stay_date"].unique()))

time_split = TimeSeriesSplit(n_splits=4)

print("\nWALK-FORWARD VALIDATION")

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

    X_fold_train = fold_train[features]
    y_fold_train = fold_train[target]

    X_fold_val = fold_val[features]
    y_fold_val = fold_val[target]

    fold_model = clone(model)
    fold_model.fit(X_fold_train, y_fold_train)

    fold_predictions = fold_model.predict(X_fold_val)

    print(f"\nFold {fold}")
    print(
        "Validation period:",
        fold_val["stay_date"].min(),
        "to",
        fold_val["stay_date"].max()
    )

    evaluate_model(
        y_fold_val,
        fold_predictions,
        f"Random Forest Fold {fold}"
    )


# Save predictions for inspection
results = test[["stay_date", "hotel", target]].copy()
results["baseline_prediction"] = baseline_predictions.values
results["random_forest_prediction"] = predictions

results.to_csv("data/forecast_predictions.csv", index=False)

print("\nPredictions saved successfully.")
