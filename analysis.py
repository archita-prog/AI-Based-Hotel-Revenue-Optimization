
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.preprocessing import load_data, preprocess_data
from src.cleaning import clean_data


# Load and prepare dataset
df = load_data(r"C:\Users\Archita Shrivastava\Downloads\archive (1)\hotel_bookings.csv")
df = preprocess_data(df)
df = clean_data(df)

# Consider completed bookings for realized-stay analysis
completed = df[df["is_canceled"] == 0].copy()

# Calculate approximate room revenue
completed["room_revenue"] = (
    completed["adr"] * completed["total_nights"]
)


# 1. Monthly booking demand
monthly_demand = (
    df.groupby(["arrival_date_year", "arrival_month_number"])
    .size()
    .reset_index(name="booking_count")
)

print("\nMonthly Booking Demand:")
print(monthly_demand.head(20))


# 2. Hotel-wise revenue
hotel_revenue = (
    completed.groupby("hotel")["room_revenue"]
    .sum()
    .sort_values(ascending=False)
)

print("\nHotel-wise Room Revenue:")
print(hotel_revenue)


# 3. Average ADR by hotel
hotel_adr = completed.groupby("hotel")["adr"].mean()

print("\nAverage ADR:")
print(hotel_adr)


# 4. Cancellation rate by hotel
cancellation_rate = (
    df.groupby("hotel")["is_canceled"].mean() * 100
)

print("\nCancellation Rate:")
print(cancellation_rate)


# 5. Visualize monthly demand
plt.figure(figsize=(12, 5))

sns.lineplot(
    data=monthly_demand,
    x="arrival_month_number",
    y="booking_count",
    hue="arrival_date_year",
    marker="o"
)

plt.title("Monthly Booking Demand by Year")
plt.xlabel("Month")
plt.ylabel("Number of Bookings")
plt.xticks(range(1, 13))
plt.tight_layout()
plt.show()


# 6. Visualize average ADR
plt.figure(figsize=(8, 5))

sns.barplot(
    x=hotel_adr.index,
    y=hotel_adr.values
)

plt.title("Average Daily Rate by Hotel")
plt.ylabel("Average ADR (€)")
plt.xlabel("Hotel")
plt.tight_layout()
plt.show()
