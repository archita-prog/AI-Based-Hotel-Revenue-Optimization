import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.preprocessing import load_data, preprocess_data
from src.cleaning import clean_data

df = load_data(r"C:\Users\Archita Shrivastava\Downloads\archive (1)\hotel_bookings.csv")
df = preprocess_data(df)
df = clean_data(df)

completed = df[df["is_canceled"] == 0].copy()
#keep completed bookings
expanded = completed.loc[
    completed.index.repeat(completed["total_nights"])
].copy()

#calculate each booking's invidual stay dates
expanded["night_offset"] = expanded.groupby(level=0).cumcount()
expanded["stay_date"] = (
    expanded["arrival_date"] + pd.to_timedelta(expanded["night_offset"], unit="D")

)

daily_demand = (
    expanded.groupby(["stay_date", "hotel"])
    .size()
    .reset_index(name="reservation_booking_count")
)


# Aggregate daily reservation-night demand
daily_demand = (
    expanded.groupby(["stay_date", "hotel"])
    .size()
    .reset_index(name="reservation_night_demand")
)

# Create a continuous date range
all_dates = pd.date_range(
    start=daily_demand["stay_date"].min(),
    end=daily_demand["stay_date"].max(),
    freq="D"
)

# Include both hotels on every date
all_hotels = daily_demand["hotel"].unique()

complete_index = pd.MultiIndex.from_product(
    [all_dates, all_hotels],
    names=["stay_date", "hotel"]
)

# Fill missing date-hotel combinations with zero demand
daily_demand = (
    daily_demand
    .set_index(["stay_date", "hotel"])
    .reindex(complete_index, fill_value=0)
    .reset_index()
)

# Sort chronologically
daily_demand = daily_demand.sort_values(
    ["hotel", "stay_date"]
).reset_index(drop=True)

print("\nDaily Demand Dataset:")
print(daily_demand.head(15))

print("\nDataset Shape:", daily_demand.shape)

# Check missing dates
print(
    "\nMissing values:",
    daily_demand.isnull().sum().sum()
)

# Save
daily_demand.to_csv(
    "data/daily_demand.csv",
    index=False
)

print("\nDaily demand dataset saved successfully.")

# Monthly demand based on actual stay dates

daily_demand["month"] = (
    daily_demand["stay_date"].dt.to_period("M")
)

monthly_stay_demand = (
    daily_demand.groupby(["month", "hotel"])
    ["reservation_night_demand"]
    .sum()
    .reset_index()
)

print("\nMonthly Stay Demand:")
print(monthly_stay_demand.head(20))


# Save monthly demand
monthly_stay_demand.to_csv(
    "data/monthly_demand.csv",
    index=False
)

print("\nMonthly demand dataset saved successfully.")


# Visualize daily demand
plt.figure(figsize=(14, 6))

sns.lineplot(
    data=daily_demand,
    x="stay_date",
    y="reservation_night_demand",
    hue="hotel"
)

plt.title("Daily Reservation-Night Demand by Hotel")
plt.xlabel("Stay Date")
plt.ylabel("Reservation-Night Demand")

plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
