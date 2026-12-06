from src.preprocessing import load_data, preprocess_data

df = load_data(r"C:\Users\Archita Shrivastava\Downloads\archive (1)\hotel_bookings.csv")

df = preprocess_data(df)

print("\nNew Dataset Shape:", df.shape)

print("\nNew Columns:")
print(df.columns.tolist())

print("\n--- DATA QUALITY CHECKS ---")

# 1. Check duplicate records
print("\nDuplicate rows:", df.duplicated().sum())

# 2. Check bookings with zero nights
print("\nBookings with zero nights:")
print((df["total_nights"] == 0).sum())

# 3. Check bookings with zero guests
print("\nBookings with zero guests:")
print((df["total_guests"] == 0).sum())

# 4. Check negative room rates
print("\nNegative ADR values:")
print((df["adr"] < 0).sum())

# 5. Check missing values
print("\nMissing values:")
print(df.isnull().sum()[df.isnull().sum() > 0])

# 6. Understand room rate distribution
print("\nADR statistics:")
print(df["adr"].describe(percentiles=[0.25, 0.50, 0.75, 0.95, 0.99]))

# 7. Check date conversion
print("\nInvalid arrival dates:", df["arrival_date"].isnull().sum())

# 1. Inspect exact duplicate records
duplicates = df[df.duplicated(keep=False)]

print("\nDuplicate records sample:")
print(duplicates.head(10))

print("\nNumber of rows involved in duplicates:", len(duplicates))

# 2. Inspect bookings with unusually high ADR
print("\nBookings with ADR above 500:")
print(
    df[df["adr"] > 500][
        ["hotel", "adr", "total_nights", "adults",
         "children", "babies", "market_segment"]
    ].sort_values("adr", ascending=False).head(15)
)

# 3. Inspect negative ADR
print("\nNegative ADR records:")
print(df[df["adr"] < 0])

# 4. Inspect zero-night bookings
print("\nZero-night bookings:")
print(
    df[df["total_nights"] == 0][
        ["hotel", "adr", "adults", "children", "babies",
         "is_canceled", "reservation_status"]
    ].head(15)
)

# 5. Inspect zero-guest bookings
print("\nZero-guest bookings:")
print(
    df[df["total_guests"] == 0][
        ["hotel", "adr", "total_nights",
         "is_canceled", "reservation_status"]
    ].head(15)
)