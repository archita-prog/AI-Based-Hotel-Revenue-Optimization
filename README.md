# RevenueIQ — Intelligent Hotel Revenue Optimization Platform

RevenueIQ is a machine learning-powered hotel revenue optimization prototype that combines demand forecasting, pricing scenario analysis, and interactive revenue analytics to support data-driven hotel pricing decisions.

The platform uses historical hotel booking data to forecast reservation-night demand, compare forecasting models, and simulate the potential revenue impact of different pricing strategies.

## Features

- **Demand Forecasting:** Predicts hotel reservation-night demand using machine learning.
- **Model Comparison:** Compares Random Forest, Gradient Boosting, Extra Trees, and a weekly seasonal baseline.
- **Pricing Scenario Analysis:** Evaluates different combinations of price changes and assumed demand responses.
- **Interactive Dashboard:** Allows users to select a hotel and adjust pricing assumptions through interactive sliders.
- **Revenue Analytics:** Compares baseline and proposed pricing scenarios using estimated revenue.
- **Model Evaluation:** Uses MAE, RMSE, and WAPE to assess forecasting performance.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Visualization | Plotly |
| Dashboard | Streamlit |
| Model Persistence | Joblib |
| Version Control | Git, GitHub |

## Dataset

The project uses the Hotel Booking Demand dataset.

**Source:** [Hotel Booking Demand — Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)

The dataset contains approximately 119,390 hotel booking records from two hotels:

- City Hotel
- Resort Hotel

It includes booking information, arrival dates, length of stay, average daily rate (ADR), guest details, and cancellation information.

## Project Workflow

### 1. Data Preprocessing and Cleaning

- Handled missing values.
- Created total nights and total guests features.
- Converted arrival information into date features.
- Removed invalid and zero-night records where appropriate.
- Separated demand-related cleaning from revenue-related cleaning.

### 2. Demand Aggregation

Completed reservations were expanded into individual stay nights to calculate daily reservation-night demand for each hotel.

The resulting daily demand data was aggregated by hotel and stay date.

### 3. Feature Engineering

Time-based and historical demand features were created:

- Day of week
- Day of month
- Month and year
- Weekend indicator
- Lag features (1, 7, 14, and 28 days)
- Rolling mean features (7 and 14 days)

Rolling features use shifted historical values to avoid incorporating the current day's target into its own features.

### 4. Demand Forecasting

Multiple models were evaluated:

- Weekly Seasonal Baseline
- Random Forest Regressor
- Gradient Boosting Regressor
- Extra Trees Regressor

A chronological train-test split and time-series cross-validation were used instead of a random split.

Random Forest was selected for the final forecasting pipeline based on its cross-validation performance.

### 5. Model Evaluation

The forecasting models were evaluated using:

- **MAE:** Mean Absolute Error
- **RMSE:** Root Mean Squared Error
- **WAPE:** Weighted Absolute Percentage Error

On the April–August 2017 holdout period, the Random Forest model achieved:

| Metric | Result |
|---|---:|
| MAE | 5.96 |
| RMSE | 8.03 |
| WAPE | 3.06% |

The weekly seasonal baseline achieved a WAPE of 4.53% on the same evaluation period.

These are retrospective evaluation results, not guaranteed future forecasting performance.

### 6. Pricing Scenario Engine

A scenario-based pricing engine evaluates different price and demand assumptions.

Example scenarios include:

| Price Change | Assumed Demand Change |
|---:|---:|
| 0% | 0% |
| +5% | -2% |
| +10% | -5% |
| +15% | -10% |
| -5% | +3% |
| -10% | +6% |

The engine calculates:

- Proposed ADR
- Adjusted forecasted demand
- Estimated revenue
- Revenue difference
- Percentage revenue change

The demand responses are illustrative, user-defined assumptions. They are not learned price elasticity estimates.

### 7. Interactive Dashboard

The Streamlit dashboard allows users to:

- Select between City Hotel and Resort Hotel.
- View actual versus predicted demand.
- Compare forecasting model performance.
- Explore pricing scenarios.
- Adjust price and demand assumptions using sliders.
- Instantly view recalculated revenue estimates.

## Project Structure

```text
RevenueIQ/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── daily_demand.csv
│   ├── monthly_demand.csv
│   ├── forecasting_features.csv
│   ├── forecast_predictions.csv
│   ├── final_forecast_predictions.csv
│   ├── model_comparison_summary.csv
│   ├── pricing_scenario_results.csv
│   └── pricing_scenario_summary.csv
│
├── models/
│   └── random_forest_demand_model.pkl
│
└── src/
    ├── preprocessing.py
    ├── cleaning.py
    ├── model_training.py
    ├── evaluation.py
    ├── model_comparison.py
    ├── forecasting_features.py
    ├── pricing_engine.py
    └── revenue_optimizer.py
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd RevenueIQ
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare project data

Download the Hotel Booking Demand dataset from Kaggle and place the raw dataset in the location expected by the preprocessing and optimization scripts.

The generated CSV files required by the dashboard should be available in the `data/` directory.

### 5. Run the dashboard

```bash
streamlit run app.py
```

The application will open in your browser.

## Important Assumptions and Limitations

- Demand is measured in reservation-nights, not verified physical room occupancy.
- The dataset does not provide reliable available-room inventory; therefore, actual occupancy and RevPAR cannot be calculated.
- Revenue figures are estimates based on ADR and forecasted demand, not audited financial results.
- The project does not learn causal price elasticity from historical data. Demand changes in the pricing engine are manually supplied assumptions.
- Forecast evaluation uses historical holdout data. The current dashboard is not a validated 30-day future forecasting system.
- Forecasting results can vary across time, as reflected in time-series cross-validation.

## Future Improvements

- Implement genuine 30-day future demand forecasting.
- Add CSV upload functionality for new hotel booking data.
- Incorporate hotel room inventory and occupancy information.
- Develop a data-driven price elasticity estimation approach.
- Include competitor pricing and market-demand signals.
- Add automated model retraining and deployment.
- Extend the dashboard with additional hotel performance indicators.

## Project Objective

RevenueIQ demonstrates how machine learning, time-series feature engineering, scenario-based pricing, and interactive analytics can be combined into a practical hotel revenue decision-support prototype.

The goal is to help hotel operators explore demand patterns and evaluate pricing decisions using data rather than relying exclusively on static reports or intuition.

## Sample Output

<img width="1877" height="712" alt="image" src="https://github.com/user-attachments/assets/5e173362-75f8-425c-8b72-9063feb22aeb" />
<img width="1622" height="395" alt="image" src="https://github.com/user-attachments/assets/18687ee2-e1f9-4673-9ac9-ee6cdd677722" />
<img width="1790" height="705" alt="image" src="https://github.com/user-attachments/assets/677efaca-f2a1-4920-9b29-0e7fce9a84cb" />
<img width="1823" height="642" alt="image" src="https://github.com/user-attachments/assets/1bdb7ee7-b71b-4d97-b0db-8df09cf757be" />
<img width="1832" height="671" alt="image" src="https://github.com/user-attachments/assets/c93a288b-e749-4b9d-bbdf-1fac82fd99bf" />
<img width="1845" height="801" alt="image" src="https://github.com/user-attachments/assets/faf305f5-d6e0-4f91-9778-0b8a969528d3" />







