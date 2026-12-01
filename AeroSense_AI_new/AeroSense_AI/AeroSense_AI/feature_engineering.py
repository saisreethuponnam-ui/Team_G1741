
import pandas as pd
import numpy as np
import os

print("=" * 60)
print("              AEROSENSE AI")
print("       CORRECTED FEATURE ENGINEERING")
print("=" * 60)

# STEP 1: Load original combined dataset
# Preserve timestamps even when PM2.5 is missing.

data = pd.read_csv(
    "dataset/processed/combined_air_quality.csv"
)

data["timestamp"] = pd.to_datetime(
    data[["year", "month", "day", "hour"]]
)

data = data.sort_values(
    ["station", "timestamp"]
).reset_index(drop=True)

print("\nOriginal dataset:", data.shape)

# STEP 2: Fill missing input measurements
# Do not fill the PM2.5 target.

input_columns = [
    "PM10", "SO2", "NO2", "CO", "O3",
    "TEMP", "PRES", "DEWP", "RAIN", "WSPM", "wd"
]

data[input_columns] = (
    data.groupby("station")[input_columns].ffill()
)

# STEP 3: Create historical lag features

lag_columns = [
    "PM2.5", "PM10", "SO2", "NO2", "CO",
    "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"
]

for column in lag_columns:

    for lag in [1] if column != "PM2.5" else [1, 3, 6, 24]:

        values = data.groupby("station")[column].shift(lag)

        previous_time = (
            data.groupby("station")["timestamp"].shift(lag)
        )

        # Ensure the observation is exactly the required
        # number of hours earlier.

        valid_time = (
            data["timestamp"] - previous_time
            == pd.Timedelta(hours=lag)
        )

        data[f"{column}_lag_{lag}"] = values.where(valid_time)

# STEP 4: Create historical rolling averages

for window in [3, 6, 24]:

    data[f"PM2.5_rolling_{window}"] = (
        data.groupby("station")["PM2.5"]
        .transform(
            lambda x: x.shift(1).rolling(
                window,
                min_periods=window
            ).mean()
        )
    )

# STEP 5: Cyclical time features

data["hour_sin"] = np.sin(
    2 * np.pi * data["hour"] / 24
)

data["hour_cos"] = np.cos(
    2 * np.pi * data["hour"] / 24
)

data["month_sin"] = np.sin(
    2 * np.pi * data["month"] / 12
)

data["month_cos"] = np.cos(
    2 * np.pi * data["month"] / 12
)

# STEP 6: Remove rows with unavailable target or history

before = len(data)

data = data.dropna().reset_index(drop=True)

print("\nRows removed:", before - len(data))

# STEP 7: Check dataset

print("\nFinal dataset shape:", data.shape)

print("\nMissing values:", data.isnull().sum().sum())

print("\nNumber of stations:", data["station"].nunique())

# STEP 8: Save corrected dataset

os.makedirs("dataset/processed", exist_ok=True)

data.to_csv(
    "dataset/processed/feature_engineered.csv",
    index=False
)

print("\nCorrected feature dataset saved!")

print("\n" + "=" * 60)
print("    CORRECTED FEATURE ENGINEERING COMPLETED!")
print("=" * 60)
