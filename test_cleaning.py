
from src.preprocessing import load_data, preprocess_data
from src.cleaning import clean_demand_data

# Load original dataset
df = load_data(r"C:\Users\Archita Shrivastava\Downloads\archive (1)\hotel_bookings.csv")

# Feature engineering
df = preprocess_data(df)

# Clean data
df = clean_demand_data(df)

print("\nOriginal dataset shape:", df.shape)
print("Cleaned dataset shape:", cleaned_df.shape)

print("\nRemaining missing values:")
print(cleaned_df.isnull().sum()[cleaned_df.isnull().sum() > 0])

print("\nRemaining negative ADR:", (cleaned_df["adr"] < 0).sum())
print("Remaining zero-night bookings:", (cleaned_df["total_nights"] == 0).sum())
print("Remaining zero-guest bookings:", (cleaned_df["total_guests"] == 0).sum())
print("Remaining ADR above 500:", (cleaned_df["adr"] > 500).sum())
