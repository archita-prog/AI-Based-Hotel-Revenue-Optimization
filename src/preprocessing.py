import pandas as pd
import numpy as np

path = r"C:\Users\Archita Shrivastava\Downloads\archive (1)\hotel_bookings.csv"


def load_data(path):

    df = pd.read_csv(path)
    return df
def preprocess_data(df):
    #create total stay duration
    df["total_nights"] = (
        df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    )

    df["total_guests"] = (
        df["adults"] + df["children"].fillna(0) + df["babies"]

    )

    month_mapping = {
        "January": 1, "February": 2,
        "March": 3, "April": 4,
        "May": 5, "June": 6,
        "July": 7, "August": 8,
        "September": 9, "October": 10,
        "November": 11, "December": 12
    }

    df["arrival_month_number"] = (
        df["arrival_date_month"].map(month_mapping)
    )

    # Create arrival date
    df["arrival_date"] = pd.to_datetime(
        dict(
            year=df["arrival_date_year"],
            month=df["arrival_month_number"],
            day=df["arrival_date_day_of_month"]
        ),
        errors="coerce"
    )

    # Display engineered features
    print(df[[
        "total_nights",
        "total_guests",
        "arrival_month_number",
        "arrival_date"
    ]].head())

    return df






