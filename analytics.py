import pandas as pd
import numpy as np

df = pd.read_csv(r"C:\Users\Archita Shrivastava\Downloads\archive (1)\hotel_bookings.csv")

#remove canceled bookings for relized booking analysis
completed = df[df["is_canceled"] == 0].copy()

# calculate total nights
completed["total_nights"] = (
    completed["stays_in_weekend_nights"] + completed["stays_in_week_nights"]

)

#calcualte room revenue
completed["room_revenue"] = (
    completed["adr"] * completed["total_nights"]
)

#hotel wise revenue
hotel_revenue = completed.groupby("hotel")["room_revenue"].sum()

print("\nHotel-wise room revenue:")
print(hotel_revenue)

print("\nAverage Length of stay:")
print(completed.groupby("hotel")["total_nights"].mean())

# cancellation rate
print(df.groupby("hotel")["is_canceled"].mean() * 100)

#visualization of hotel revenue

import matplotlib.pyplot as plt
hotel_revenue.plot(kind="bar", figsize=(8, 5))
plt.title("Estimated Room Revenue by Hotel")
plt.ylabel("Revenue (dataset currency)")
plt.xlabel("Hotel")
plt.tight_layout()
plt.show()