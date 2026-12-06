import pandas as pd
import numpy as np

df = pd.read_csv(r"C:\Users\Archita Shrivastava\Downloads\archive (1)\hotel_bookings.csv")


# Monthly bookings by hotel
monthly_bookings = (
    df.groupby(["arrival_date_month", "hotel"])
    .size()
    .unstack()
)

print("\nMonthly Bookings by Hotel:")
print(monthly_bookings)

# Average room price by hotel
hotel_adr = df.groupby("hotel")["adr"].mean()

print("\nAverage ADR by Hotel:")
print(hotel_adr)

# Average room price by month
monthly_adr = df.groupby("arrival_date_month")["adr"].mean()

print("\nMonthly ADR:")
print(monthly_adr)

# Cancellation percentage by hotel
cancellation_rate = (
    df.groupby("hotel")["is_canceled"].mean() * 100
)

print("\nCancellation Rate by Hotel:")
print(cancellation_rate)

# Booking distribution by market segment
print("\nMarket Segment Distribution:")
print(df["market_segment"].value_counts())


import matplotlib.pyplot as plt

# Monthly bookings visualization
monthly_bookings.plot(kind="bar", figsize=(12, 6))

plt.title("Monthly Bookings by Hotel Type")
plt.xlabel("Month")
plt.ylabel("Number of Bookings")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ADR comparison
hotel_adr.plot(kind="bar", figsize=(8, 5))

plt.title("Average Daily Rate by Hotel")
plt.ylabel("ADR")
plt.tight_layout()
plt.show()

