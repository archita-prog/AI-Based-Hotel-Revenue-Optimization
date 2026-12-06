
import pandas as pd


def clean_data(df):

    df = df.copy()

    # 1. Handle missing values
    df["children"] = df["children"].fillna(0)
    df["country"] = df["country"].fillna("Unknown")

    # 2. Remove invalid negative ADR records
    df = df[df["adr"] >= 0].copy()

    # 3. Remove zero-night bookings for room-demand analysis
    df = df[df["total_nights"] > 0].copy()

    # 4. Remove bookings with zero guests
    df = df[df["total_guests"] > 0].copy()

    # 5. Exclude extreme ADR values from initial pricing analysis
    # Use a conservative threshold for now
    df = df[df["adr"] <= 500].copy()

    return df


def clean_demand_data(df):
    df = df.copy()

    # Fill missing children values
    df["children"] = df["children"].fillna(0)

    # Exclude bookings that contribute no room-nights
    df = df[df["total_nights"] > 0].copy()

    return df
